# Direction 3 Identifiability: Separating Drifting Weights from State and Age Without Injected Noise

Corrected after Lead's review (distinguishing unwhitened OLS error from the exact GLS/Bayes Gaussian bound, and noting deterministic whitening into TD surprises). Plain words, no LaTeX.

---

## 1. Setup

An agent lives one uninterrupted deterministic life (s_t, w_t, a_t, r_t, s_{t+1}) for t = 0, ..., N - 1 in a fixed stationary body s_{t+1} = f(s_t, a_t), r_t = r(s_t, a_t), with deterministic policy a_t = pi(s_t; w_t) and NO injected act noise.

Along this life, the realized H-step discounted return from step t, R_t = sum_{k=0}^{H-1} gamma^k r_{t+k}, satisfies the exact telescoping identity (up to the gamma^H V(s_{t+H}) tail):

  R_t  =  V^{w_t}(s_t)  +  sum_{k=0}^{H-1} gamma^{k+1} [ V^{w_{t+k+1}}(s_{t+k+1}) - V^{w_{t+k}}(s_{t+k+1}) ].

Thus "age" is not a physical variable in a stationary body; the two real confounders of rule value V^{w_t}(s_t) in lived returns R_t are:
1. **Physical state s_t** (via V^{w_t}(s_t)'s dependence on s_t), and
2. **Future weight drift** (the sum over w_{t+k+1} - w_{t+k} during the H-step evaluation window).

---

## 2. Exact non-parametric identifiability barriers (when the body is unconstrained off the lived rows)

*Scope note:* These barriers hold for a body that can vary arbitrarily off the lived (s, a) manifold. A body with shared parametric or physical structure linking visited and unvisited actions can escape them.

1. **Low-rank weight drift barrier.**
   Suppose the lived weight path {w_t - w_0 : t < N} lies in an r-dimensional subspace U of weight space (for example, r = 1 for monotone drift along a periodic gait with constant per-stride gradient update). Then at any revisited physical state s, the actions realized by the life vary at most inside the r-dimensional image of J_w(s) U (to first order, where J_w(s) = d pi(s; w)/dw). Any modification of the body of the form h(s) . (a - pi(s; w(s))) that vanishes on that r-dimensional manifold leaves every lived row (s_t, a_t, r_t, s_{t+1}) bit-for-bit unchanged while shifting the true rule-direction slope dJ/dw arbitrarily along every orthogonal direction. For r < dim(A), at least dim(A) - r actuator directions remain unidentified at every state regardless of life length N. (Extends AstraSlopeAfter from frozen weights to low-rank drifting weights.)

2. **Non-overlap (state-weight collinearity) barrier for splitting returns.**
   Even along the weight trajectory that WAS lived, if distinct weights w_{t_1} != w_{t_2} visit disjoint regions of state space (e.g., as skill rises, velocity rises monotonically and earlier states are never revisited), then w_t is an exact function w(s_t) on the lived rows. Any additive split of returns V(s, w) = V_1(s) + V_2(w) is strictly non-identifiable without structural assumptions: for any function psi of w, adding psi(w(s)) to V_1(s) and subtracting psi(w) from V_2(w) leaves V_1(s_t) + V_2(w_t) unchanged on every lived row (note: an arbitrary phi(s) works only when it factors through w(s)). This blocks splitting returns into state effect vs weight effect, not learning the transition law itself.

3. **Future-drift confounder (not a structural barrier).**
   Even when s_{t_1} = s_{t_2} is revisited under w_{t_1} != w_{t_2}, if weights climb rapidly during [t_1, t_1 + H] and plateau during [t_2, t_2 + H], then R_{t_1} inherits future return gains from w_{t_1 + k}, confounding raw multi-step return comparisons R_{t_2} - R_{t_1} (this is a confounder in raw R_t, not an impossibility barrier: whitening or modeling the known future weights addresses it).

---

## 3. Exact quantitative overlap formulas (two distinct statements)

Consider the linear-in-direction model on N lived rows:
  R  =  X_s beta  +  X_a g*  +  xi,
where X_s in R^{N x p} holds the state baseline features, X_a in R^{N x d} has rows x_t = f(s_t) outer (a_t - pi_0(s_t)), g* in R^d is the d-dimensional rule-direction slope vector, and xi has mean 0 and covariance Sigma in R^{N x N} (positive definite).

### 3A. Exact Bayes / GLS posterior MSE under a stated Gaussian model

Assume the stated Gaussian model: prior g* ~ N(0, tau_g^2 I_d), improper flat prior on the nuisance state baseline beta in R^p (exact profiling out of span(X_s)), and Gaussian error xi ~ N(0, Sigma) independent of (X_s, X_a).

Define the Sigma^(-1)-orthogonal projection matrix perpendicular to span(X_s):
  M  :=  Sigma^(-1) - Sigma^(-1) X_s (X_s^T Sigma^(-1) X_s)^+ X_s^T Sigma^(-1).

Then the exact Bayes posterior covariance of g* given R (after profiling out beta in the Sigma^(-1) metric, while keeping the prior N(0, tau_g^2 I_d) on all d coordinates of g*) is:
  Cov(g* | R)  =  ( (1 / tau_g^2) I_d  +  X_a^T M X_a )^(-1).

Therefore, along any unit direction u in R^d (||u|| = 1), EVERY estimator constructed from R alone under this Gaussian model has Bayes relative squared error at least:
  E[ (g_hat(u) - <g*, u>)^2 ] / tau_g^2  >=  (1 / tau_g^2) * u^T ( (1 / tau_g^2) I_d + X_a^T M X_a )^(-1) u.

Notice why this differs sharply from unwhitened OLS:
1. With correlated xi (e.g., overlapping multi-step returns R_t), Sigma^(-1) WHITENS the overlap, so X_a^T M X_a is strictly LARGER than the unwhitened OLS precision (never smaller!).
2. In a deterministic body, R_t - gamma R_{t+1} = r_t (up to the horizon tail), so xi is NOT exogenous noise -- it is the unknown part of the state value V(s_{t+1}). Applying the whitening operator (I - gamma S) directly turns overlapping returns R_t into one-step TD surprises r_t + gamma V(s_{t+1}) - V(s_t), which removes the variance of all H - 1 later turns!
3. Keeping the prior (1 / tau_g^2) I_d on all d coordinates uses shrinkage across correlated directions, so the Bayes MSE along u can stay small even when the Schur complement q_eff(u) = 1 / (u^T G_perp^(-1) u) is smaller than in unregularized OLS.

### 3B. Expected variance of ONE specific method: unwhitened OLS / ridge regression of R_t (Route C)

Now restrict to ONE specific estimator: unwhitened regression of R_t on X_perp = P_S^perp X_a (Frisch-Waugh-Lovell projection in the Euclidean metric, ignoring Sigma^(-1) whitening). Let G_perp = (1 / N) X_perp^T X_perp, q_eff(u) = 1 / (u^T G_perp^(-1) u), sigma_xi^2 = (1 / N) tr(Sigma), and define the unwhitened OLS autocorrelation inflation along u:
  tau_corr(u) := (u^T G_perp^(-1) X_perp^T Sigma X_perp G_perp^(-1) u) / ( N * sigma_xi^2 * (u^T G_perp^(-1) u) ).

Then the exact variance of the unwhitened OLS estimator <g_hat_OLS, u> is:
  Var( <g_hat_OLS, u> )  =  ( tau_corr(u) * sigma_xi^2 ) / ( N * q_eff(u) ).

So for THIS unwhitened OLS method (Route C), achieving Var / tau_g^2 < (1 - rho) / rho (needed for relative error rho = 0.70, i.e., SNR_OLS^2 > 0.43) requires effective Euclidean overlap:
  q_eff(u)  >  ((1 - rho) / rho) * (tau_corr(u) / N) * (sigma_xi / tau_g)^2.

---

## 4. Concrete numbers for Route C (unwhitened OLS of R_200) on HalfCheetah at N = 7,200 complete rows

These numbers apply ONLY to unwhitened OLS of R_200 (Route C), NOT to whitened/TD estimators or to models with shared physical structure. With sigma_xi in [30, 50] and 1-step slope scale tau_g in [2.3, 5.8], the ratio sigma_xi / tau_g spans **5.2 to 21.7**:
- **Varied lives (i.i.d. act spread 0.1, tau_corr ~ 1):** Route C needs sqrt(q_eff) > sqrt(0.43 / 7200) * (5.2 to 21.7) = **0.04 to 0.17** rms/joint -- spanning right across the 0.10 spread of varied_lives_50000.pt (knife-edge for unwhitened Route C).
- **Kept lives (episode-frozen weights, no injected noise -- pre-read structural ceiling):** Weights change only 9 times in episodes 1..9 (at most 9 distinct weight vectors). Even with ZERO noise and an oracle baseline, a linear predictor fitted from at most 9 distinct weight vectors spans at most 9 of 42 isotropic directions (Wait: note a single nonlinear policy pi(s; w_k) - pi(s; w_0) varies with s, so X_a = f(s) outer (pi(s; w_k) - pi(s; w_0)) CAN have rank > 9 if the 9 weight vectors induce state-dependent action shifts across 7 PCA features x 6 joints, whereas in pure weight space with 9 vectors, average relative squared error over 42 isotropic directions is at least (42 - 9)/42 = 0.786 -- so in weight-only space, kept lives cannot pass the 0.70 bar on average! We state this 0.786 rank ceiling before reading the kept results, and will also check the actual empirical singular values of X_a on kept rows to see how much state-dependent nonlinearity raises its effective rank beyond 9.). Additionally, persistent episode-level policy differences inflate tau_corr for unwhitened R_200 regression to ~20-100.
- **Secondary test (whitened Route C):** Whitening R_t into 1-step TD surprises r_t + gamma V_hat(s_{t+1}) - V_hat(s_t) (with V_hat fitted strictly on the 10,000 lived rows, no TD7 critic) directly tests how much removing the overlapping future returns cuts Route C's error on both varied and kept lives.
