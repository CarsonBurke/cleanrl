# Making Near-Optimal Bayes-Adaptive Control Survive Reality

This report extends the noiseless linear bandit theorem in [PROBLEM.md](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/PROBLEM.md) to:
**(a) model misspecification** ($|R(x) - \langle \theta^*, \phi(x) \rangle| \le \varepsilon$),
**(b) sub-Gaussian observation noise** (standard deviation / proxy $\sigma$), and
**(c) nonlinear function classes** via eluder dimension ($\dim_E(\mathcal{F}, \omega)$).

Every theorem is explicitly tagged as **[Machine-Checked]** (Lean 4.37.1 + Mathlib, zero `sorry`, zero custom axioms, zero `native_decide`, concrete satisfiable instances included), **[Paper Proof]**, or **[Conjecture]**.

## Contents & Files

All files reside inside `/home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/`:

- [MisspecifiedLinear.lean](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean) — Core noiseless theorem, audit of `PROBLEM.md` (exact-consistency failure & Thompson Sampling counterexample), matrix lemmas, master subsequence determinant inequality, and $\varepsilon$-band misspecified linear bandit bounds (9 machine-checked theorems, ~8.5 s).
- [EluderRobust.lean](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/EluderRobust.lean) — Exact vs. robust eluder dimension, proof that $\dim_E(\mathcal{F}_{\text{1D-lin}}, \omega) \to \infty$ as $\omega \to 0^+$, 1-bucket nonlinear pure-misspecification theorem, and general eluder width-count and regret-sum theorems (5 machine-checked theorems, ~7.3 s).
- [NoisyOFUL.lean](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/NoisyOFUL.lean) — Failure of fixed $\ell_\infty$ bands under noise, exact ridge error decomposition, exact regularization & $\varepsilon\sqrt{t}$ misspecification bias bounds (no extra $\sqrt{d}$), sharp Padé elliptical potential bound, unified and threshold-split Misspecified OFUL regret theorems, and adaptive sub-Gaussian martingale tail bound (9 machine-checked theorems, ~9.3 s).
- [test_adversarial.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/test_adversarial.py), [test_killers.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/test_killers.py) — Adversarial numerical experiments.
- [practical_8000.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/practical_8000.py), [practical_extra.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/practical_extra.py) — Quantitative regime tables for $N = 8000$, $\sigma/\Delta \in [0.02, 0.05]$.

---

## 1. Setup & Notation

- Behavior/action set $X$, feature map $\phi: X \to \mathbb{R}^d$ with $\|\phi(x)\|_2 \le L$.
- Parameter domain $\Theta \subseteq \{\theta \in \mathbb{R}^d : \|\theta\|_2 \le S\}$, containing true approximation $\theta^* \in \Theta$.
- True return $R: X \to \mathbb{R}$ with optimal behavior $x^* \in \arg\max_{x \in X} R(x)$ and per-world range $\Delta \ge \sup_x R(x) - \inf_x R(x)$.
- **Misspecification**: $\forall x \in X,\; |R(x) - \langle \theta^*, \phi(x) \rangle| \le \varepsilon$ (nonlinear case: $\exists f^* \in \mathcal{F},\; \|R - f^*\|_\infty \le \varepsilon$).
- **Observation noise**: $y_t = R(x_t) + \eta_t$, where $\eta_t$ is conditionally $\sigma$-sub-Gaussian ($\mathbb{E}[e^{\lambda \eta_t} \mid \mathcal{H}_{t-1}] \le e^{\lambda^2 \sigma^2 / 2}$, implying $\mathrm{Var}(\eta_t \mid \mathcal{H}_{t-1}) \le \sigma^2$).
- **Cumulative regret**: $\mathrm{Reg}_N = \sum_{t=1}^N (R(x^*) - R(x_t))$.

---

## 2. Audit of `PROBLEM.md`: What Is False or Incomplete

### 2.1 False Claim (Under Per-World $\Delta$): Thompson Sampling Bound $\le d \cdot \Delta$ **[Machine-Checked]**

`PROBLEM.md` defines $\Delta$ as *"an upper bound on $\max R - \min R$"* and claims for Thompson Sampling:
> *"By probability matching $\mathbb{E}[\max R_{\theta'}] = \mathbb{E}[\max R_\theta]$, so expected regret comes only from span-increasing episodes: also $\le d \cdot \Delta$."*

This is **FALSE** if $\Delta = \Delta_{\text{per-}\theta} := \sup_\theta (\max_x R_\theta(x) - \min_x R_\theta(x))$ (the range needed by Optimism, which holds under $\Delta_{\text{per-}\theta}$ alone).

**Counterexample** (machine-checked in [MisspecifiedLinear.lean:260-301](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L260-L301), theorems `thompson_counterexample_formula` and `thompson_counterexample_exceeds_d_Delta`):
- Take $d = 1$, $X = \{0, 1\}$, $\phi(0) = 0$, $\phi(1) = 1$.
- Prior: $\mathbb{P}(\theta = +1) = p \in (0, 1/2)$, $\mathbb{P}(\theta = -1) = 1 - p$.
- Per-world range: for $\theta = +1$, $R \in \{0, 1\}$ (range $1$); for $\theta = -1$, $R \in \{-1, 0\}$ (range $1$). So $\Delta_{\text{per-}\theta} = 1$ and $d \cdot \Delta_{\text{per-}\theta} = 1$.
- Playing $x = 0$ ($\phi(0) = 0$) yields $R_\theta(0) = 0$ in both worlds, leaving the posterior unchanged! Playing $x = 1$ reveals $\theta$ immediately, yielding $0$ regret thereafter.
- Exact expected cumulative regret over $N$ episodes:
  - Given $\theta = +1$ (prob $p$): regret $1$ at round $t$ iff $\theta'_1 = \dots = \theta'_t = -1$ (prob $(1-p)^t$), contributing $p \sum_{t=1}^N (1-p)^t = (1-p)(1 - (1-p)^N)$.
  - Given $\theta = -1$ (prob $1-p$): regret $1$ once on the first draw of $+1$ within $N$ rounds (prob $1 - (1-p)^N$), contributing $(1-p)(1 - (1-p)^N)$.
  - **Total**:
    $$\mathbb{E}[\mathrm{Reg}_N^{\mathrm{TS}}] = 2(1 - p)\big(1 - (1 - p)^N\big) \xrightarrow{N \to \infty} 2(1 - p) > 1 = d \cdot \Delta_{\text{per-}\theta} \quad \forall p < \tfrac{1}{2}.$$
  At $p = 0.1, N = 30$, $\mathbb{E}[\mathrm{Reg}_{30}^{\mathrm{TS}}] \approx 1.724 > 1$ (verified both in Lean and via 20,000 Monte Carlo runs in `test_adversarial.py`: $1.870 \pm 0.057$ vs. exact $1.800$ at $N=100$; $1.833 \pm 0.079$ vs. $1.889$ at $p=0.05$).

**Why the proof in `PROBLEM.md` breaks**: Probability matching gives $\mathbb{E}[R_\theta(x^*) - R_\theta(x_t)] = \mathbb{E}[(R_{\theta'_t}(x_t) - R_\theta(x_t))\mathbf{1}_{\phi(x_t) \notin S_{t-1}}]$. On a span-increasing episode, the integrand is $R_{\theta'_t}(x_t) - R_\theta(x_t)$ (comparing **two different worlds** $\theta'_t$ and $\theta$ on the same action), NOT $R_\theta(x^*) - R_\theta(x_t)$! In our counterexample, $R_{+1}(1) - R_{-1}(1) = 2 = 2\Delta_{\text{per-}\theta}$.

**Sharp correction** **[Paper Proof]**:
- Under the **global** range $\Delta_{\text{global}} := \sup_{\theta, x} R_\theta(x) - \inf_{\theta, x} R_\theta(x)$, the bound $\mathbb{E}[\mathrm{Reg}_N^{\mathrm{TS}}] \le d \cdot \Delta_{\text{global}}$ **is true** (since $R_{\theta'_t}(x_t) - R_\theta(x_t) \le \Delta_{\text{global}}$).
- Under the **per-world** range $\Delta_{\text{per-}\theta}$, the sharp bound is **$2 d \cdot \Delta_{\text{per-}\theta}$** (and $(2d - 1)\Delta_{\text{per-}\theta}$ if $0 \notin \phi(X)$: step $t=1$ is span-increasing with actual regret $\le \Delta_{\text{per-}\theta}$, and after $t=1$ every consistent $\theta, \theta'$ agrees on $x_1$, so $|R_{\theta'}(x) - R_\theta(x)| \le |R_{\theta'}(x) - R_{\theta'}(x_1)| + |R_\theta(x) - R_\theta(x_1)| \le 2\Delta_{\text{per-}\theta}$).

### 2.2 Missing Technical Hypotheses in `PROBLEM.md`

- **Unbounded $\Theta$ / attainment of $\max$**: In both the bandit and MDP forms, *"keep every $\theta$ consistent with all observations; play $x_t$ maximizing $\max_{\text{consistent }\theta} R_\theta(x)$"* leaves $\Theta$ unconstrained. If $\Theta = \mathbb{R}^d$, then $\sup_{\text{consistent }\theta} \langle \theta, \phi(x) \rangle = +\infty$ for every $\phi(x) \notin S_{t-1}$, making $\arg\max$ ill-defined (the proof survives only if $\Theta$ is bounded/compact and maxima are attained, or via an explicit rule that plays any out-of-span feature when the supremum is $+\infty$).
- The core noiseless theorem (`core_noiseless_regret_bound`, [MisspecifiedLinear.lean:152-182](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L152-L182)) and the exact nonlinear eluder analogue (`exact_eluder_regret_bound`, [EluderRobust.lean:70-139](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/EluderRobust.lean#L70-L139)) are both **true** and **[Machine-Checked]** under attainment.

---

## 3. Failure of Exact Consistency & Correct Tolerance Rules

### 3.1 Exact Consistency Breaks Catastrophically Under Any $\varepsilon > 0$ or $\sigma > 0$ **[Machine-Checked]**

Requiring $\Theta_t^{\text{exact}} = \{\theta \in \Theta : \forall s \le t,\; \langle \theta, \phi(x_s) \rangle = y_s\}$ fails in **two distinct ways**:

1. **Immediate Feasibility Collapse** (`exact_consistency_empty_under_tiny_misspec`, [MisspecifiedLinear.lean:206-218](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L206-L218)): For *every* $\varepsilon > 0$, even in $d=1$ with $\phi(x_0)=\phi(x_1)=1$, $R(x_0)=+\varepsilon, R(x_1)=-\varepsilon$, $\theta^*=0$ fits within $\varepsilon$, yet $\Theta_2^{\text{exact}} = \emptyset$. Under any continuous noise $\sigma > 0$, repeating any action once makes $\Theta_2^{\text{exact}} = \emptyset$ almost surely.
2. **Unbounded Lever-Arm Amplification Before Emptiness** (`exact_consistency_lever_arm_amplification`, [MisspecifiedLinear.lean:223-249](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L223-L249)): For *every* $\varepsilon > 0$ and *every* $M > 0$, in $d=1$ with $\|\phi(x)\|_2 \le 1$, playing a small feature $\phi(x_0) = \gamma = \min(1, \varepsilon/(2M))$ with $R(x_0) = \varepsilon$ ($\theta^* = 0$) forces the unique exactly consistent parameter $\theta = \varepsilon/\gamma \ge 2M$, producing prediction error $> M$ on unit feature $\phi(x_1) = 1$.

### 3.2 Why Fixed $\ell_\infty$ Tolerance Fails Under Noise, and Naive OFUL Fails Under Misspecification

| Regime | Naive Rule That Fails | Mechanism of Failure | Correct Tolerance Rule |
|---|---|---|---|
| $\varepsilon > 0, \sigma = 0$ (linear) | Exact equality $\Theta_t^{\text{exact}}$ | Empty set ($t=2$) & $1/\gamma$ lever-arm explosion | **$\ell_\infty$ band** $\Theta_{t-1}^\infty(\varepsilon) = \{\theta \in \Theta : \forall s < t,\; |\langle\theta, \phi(x_s)\rangle - y_s| \le \varepsilon\}$ |
| $\varepsilon > 0, \sigma = 0$ (linear) | Uninflated OFUL ($\beta_t = \sqrt{\lambda}S$) | Confidence shrinks to $0$ around biased $\hat{\theta}_t$; locks onto suboptimal arms (**100% linear regret** in `test_killers.py` A2) | $\Theta_{t-1}^\infty(\varepsilon)$ (best!) or **Misspecified OFUL** with $+\varepsilon\sqrt{t}$ |
| $\sigma > 0, \varepsilon \ge 0$ (linear) | Fixed $\ell_\infty$ band $|\langle\theta,\phi(x_s)\rangle - y_s| \le \tau$ | Cannot average noise across repeats; width never shrinks below $2(\tau - \sigma)$ (**100% linear regret** in `NoisyOFUL.lean:48` & `test_killers.py` B1/B2) | **Ridge $\ell_2$ ellipsoid** $\mathcal{C}_{t-1} = \{\theta : \|\theta - \hat{\theta}_{t-1}\|_{V_{t-1}} \le \beta_{t-1}\}$ with $\beta_t = \sqrt{\lambda}S + \varepsilon\sqrt{t} + \sigma\sqrt{d\log(1 + \frac{tL^2}{d\lambda}) + 2\log\frac{1}{\delta}}$ |
| $\varepsilon > 0, \sigma = 0$ (nonlinear $\mathcal{F}$) | Exact equality | Empty set | **Functional $\ell_\infty$ band** $\mathcal{F}_{t-1}^\infty(\varepsilon) = \{f \in \mathcal{F} : \forall s < t,\; |f(x_s) - y_s| \le \varepsilon\}$ |
| $\sigma > 0, \varepsilon \ge 0$ (nonlinear $\mathcal{F}$) | Fixed $\ell_\infty$ band | Fails to average noise | **Least-squares $\ell_2$ ball** $\mathcal{F}_{t-1} = \{f \in \mathcal{F} : \sum_{s<t}(f(x_s) - \hat{f}_{t-1}(x_s))^2 \le \beta_{t-1}^2\}$ |

**Important geometric distinction discovered in `test_killers.py` (Killer A1)**: When $\sigma = 0$ and $\varepsilon > 0$, $\Theta_{t-1}^\infty(\varepsilon) \subsetneq \mathcal{C}_{t-1}(\text{OFUL})$. On $d$ orthogonal arms with gap $\approx \sqrt{d}\,\varepsilon$, $\Theta_{t-1}^\infty(\varepsilon)$ forms a tight **hypercube** $[-\varepsilon, \varepsilon]^d$ (giving bonus $\varepsilon$ on explored axes and $\sqrt{d}\,\varepsilon$ on the diagonal $x^*$), finding $x^*$ in $d$ steps ($0.22$ regret for $d=4$; $0.67$ for $d=9$), whereas $\ell_2$ Misspecified OFUL uses a circumscribed **sphere** of radius $\varepsilon\sqrt{d}$ (giving bonus $\varepsilon\sqrt{d}$ on the explored axes too!) and suffers $100\%$ linear regret ($112.5$ for $d=4$; $149.7$ for $d=9$; $224.2$ for $d=25$). Thus **$\ell_\infty$-band optimism strictly dominates $\ell_2$-OFUL in the noiseless misspecified regime**, while **$\ell_2$-OFUL is required once $\sigma > 0$**. (When both $\sigma > 0$ and $\varepsilon > 0$ with bounded noise, one can intersect both sets.)

---

## 4. Explicit Regret Bounds Across All Three Extensions

### 4.1 Extension (a): Pure Misspecification ($\varepsilon > 0, \sigma = 0$) **[Machine-Checked]**

Under $\varepsilon$-band optimism $\tilde{\theta}_t \in \Theta_{t-1}^\infty(\varepsilon)$, $\theta^* \in \Theta_{t-1}^\infty(\varepsilon)$ always holds (`theta_star_mem_epsBand`), and per-step regret satisfies $r_t \le \langle \delta_t, \phi(x_t) \rangle + 2\varepsilon$ with $\delta_t = \tilde{\theta}_t - \theta^*$, $\|\delta_t\|_2 \le 2S$, and $|\langle \delta_t, \phi(x_s) \rangle| \le 2\varepsilon$ for all $s < t$.

**Theorem 4.1 (Master Subsequence Determinant Inequality, $N$-Independent)** **[Machine-Checked: `master_subsequence_det_ineq`, [MisspecifiedLinear.lean:542-706](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L542-L706)]**:
For *any* threshold $\omega > 0$, *any* $\lambda > 0$, and *any* $K$ rounds $t_1 < \dots < t_K$ satisfying $\langle \delta_{t_k}, \phi(x_{t_k}) \rangle \ge \omega$:
$$\sum_{k=0}^{K-1} \log\!\left(1 + \frac{\omega^2}{4\lambda S^2 + 4 k \varepsilon^2}\right) \le d \log\!\left(1 + \frac{K L^2}{d \lambda}\right).$$

Notice that restricting the Gram matrix to the $K$ exceedance rounds **eliminates all dependence on $N$**! Even better, this single inequality unifies both regimes:
- **Exact recovery at $\varepsilon = 0$**: dividing by $\log(1/\lambda)$ and sending $\lambda \to 0^+$ yields $K \le d$ (recovering the exact core theorem!).
- **Telescoping exceedance bound ($\lambda = \varepsilon^2 / S^2$, $a = \omega^2 / (4\varepsilon^2)$)** **[Machine-Checked: `subsequence_telescoping_bound`, [MisspecifiedLinear.lean:775-814](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L775-L814)]**:
  $$a \log\!\left(1 + \frac{K}{a + 1}\right) \le d \log\!\left(1 + \frac{K S^2 L^2}{d \varepsilon^2}\right).$$
  Because the LHS grows as $a \log K$ and the RHS grows as $d \log K$, **$K$ is bounded independently of $N$ for EVERY $\omega > 2\varepsilon\sqrt{d}$ (i.e., $a > d$)**!

Three explicit regret corollaries follow directly:

1. **General Sharp Finite-$N$ Bound** **[Machine-Checked: `misspecified_linear_regret_bound`, [MisspecifiedLinear.lean:885-975](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L885-L975)]**:
   For any $(\omega, \lambda, K_0)$ violating the master inequality at $K_0$:
   $$\mathrm{Reg}_N \le (K_0 - 1)\Delta + N(2\varepsilon + \omega).$$
2. **Logarithmic-$K_0$ Finite-$N$ Bound (Zero $\log N$!)** **[Machine-Checked: `misspecified_linear_regret_log_K`, [MisspecifiedLinear.lean:1057-1109](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L1057-L1109)]**:
   Setting $\lambda = \omega^2 / (8 S^2)$, whenever $8(K_0 - 1)\varepsilon^2 \le \omega^2$ and $d \log(1 + \frac{8 K_0 S^2 L^2}{d \omega^2}) < K_0 \log 2$:
   $$\mathrm{Reg}_N \le (K_0 - 1)\Delta + N(2\varepsilon + \omega) = O\!\left(d \Delta \log\!\left(1 + \frac{SL}{\varepsilon\sqrt{d}}\right) + \varepsilon N \sqrt{d \log\!\left(1 + \frac{SL}{\varepsilon\sqrt{d}}\right)}\right).$$
   Furthermore, dyadic peeling over $\omega \in [\omega^*, \Delta]$ **[Paper Proof]** integrates $\int_{\omega^*}^\Delta d\log(SL/\omega)\,d\omega = d\Delta(1 + \log_+(SL/\Delta))$, removing $\log(1/\varepsilon)$ from the constant term:
   $$\mathrm{Reg}_N \le O\!\left(d \Delta \Big(1 + \log_+\frac{SL}{\Delta}\Big) + \varepsilon N \sqrt{d \log\!\left(1 + \frac{SL}{\varepsilon\sqrt{d}}\right)}\right).$$
3. **Asymptotic Minimax-Rate Bound (Zero Log Factor!)** **[Machine-Checked: `misspecified_linear_regret_asymptotic_sqrt_d`, [MisspecifiedLinear.lean:980-1047](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/MisspecifiedLinear.lean#L980-L1047)]**:
   Taking $a = 2d$ ($\omega = 2\sqrt{2d}\,\varepsilon$):
   $$\mathrm{Reg}_N \le \frac{(2d + 1)^2 S^2 L^2}{d \varepsilon^2}\,\Delta + 2(1 + \sqrt{2d})\,\varepsilon N.$$
   Taking $a = (1 + \eta)d$ with $\eta \to 0^+$ **[Paper Proof]** yields the asymptotic average regret bound:
   $$\limsup_{N \to \infty} \frac{\mathrm{Reg}_N}{N} \le 2(1 + \sqrt{d})\,\varepsilon,$$
   matching the Lattimore–Szepesvári–Weisz (2020) lower bound $\Omega(\varepsilon \sqrt{d / \log k})$ up to a constant factor $2$, **without knowing $N$ or solving Kiefer–Wolfowitz optimal designs**.

---

### 4.2 Extension (b): Observation Noise $\sigma$ + Misspecification $\varepsilon$ (Misspecified OFUL)

Let $V_t = \lambda I_d + \sum_{s=1}^{t} \phi(x_s)\phi(x_s)^\top$ and $\hat{\theta}_t = V_t^{-1} \sum_{s=1}^t y_s \phi(x_s)$.

**Theorem 4.2 (Exact Ridge Confidence Ellipsoid)**:
- **[Machine-Checked: `ridge_error_decomp`, `reg_bias_V_norm_sq_le`, `misspec_bias_V_norm_sq_le`, `ridge_confidence_ellipsoid`, [NoisyOFUL.lean:369-541](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/NoisyOFUL.lean#L369-L541)]**:
  Decomposing $\hat{\theta}_t - \theta^* = -\lambda V_t^{-1}\theta^* + V_t^{-1}\Phi_t^\top e + V_t^{-1}\Phi_t^\top \eta$, the regularization bias satisfies $\|-\lambda V_t^{-1}\theta^*\|_{V_t} \le \sqrt{\lambda} S$, and the misspecification bias satisfies the **exact, $\sqrt{d}$-free** bound:
  $$\left\|V_t^{-1} \sum_{s=1}^t e_s \phi(x_s)\right\|_{V_t} \le \varepsilon \sqrt{t}$$
  (sharpening looser $\sum_s \|\phi_s\|_{V_t^{-1}} \le \sqrt{dt}$ bounds by $\sqrt{d}$!).
- **[Paper Proof — Abbasi-Yadkori, Pál, Szepesvári (2011), Theorem 1]**: For conditionally $\sigma$-sub-Gaussian noise $\eta_s$, with probability $\ge 1 - \delta$, simultaneously for all $t \ge 0$:
  $$\left\|\sum_{s=1}^t \eta_s \phi(x_s)\right\|_{V_t^{-1}} \le \sigma \sqrt{2\log\frac{\det(V_t)^{1/2}\det(\lambda I_d)^{-1/2}}{\delta}} \le \sigma \sqrt{d \log\!\left(1 + \frac{t L^2}{d\lambda}\right) + 2\log\frac{1}{\delta}}.$$
  (Note: the fixed-direction adaptive martingale Azuma–Hoeffding tail `adaptive_subgaussian_tail` is **[Machine-Checked]** in [NoisyOFUL.lean:982-996](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/NoisyOFUL.lean#L982-L996); the continuous Laplace method of mixtures over $\mathbb{R}^d$ yielding the $\det(V_t)^{1/2}$ self-normalized bound is cited as **[Paper Proof]**.)
- Combining via the machine-checked $V_t$-norm triangle inequality gives $\theta^* \in \mathcal{C}_t = \{\theta : \|\theta - \hat{\theta}_t\|_{V_t} \le \beta_t\}$ for all $t$ with probability $\ge 1 - \delta$, where:
  $$\beta_t(\lambda, \delta) := \sqrt{\lambda}\, S + \varepsilon \sqrt{t} + \sigma \sqrt{d \log\!\left(1 + \frac{t L^2}{d\lambda}\right) + 2\log\frac{1}{\delta}}.$$

**Theorem 4.3 (Sharpened Misspecified OFUL Regret Bound)** **[Machine-Checked given confidence event: `pade_log_ineq`, `misspecified_oful_regret_unified_pade`, `misspecified_oful_regret_threshold_split`, [NoisyOFUL.lean:551-969](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/NoisyOFUL.lean#L551-L969)]**:

Using our sharp Padé inequality $\forall u \ge 0,\; u \le (1 + u/2)\log(1 + u)$ (improving the standard Abbasi–Yadkori factor $2$ to $1 + \tau^2/2 \to 1$) and exact closed-form optimization over the log-determinant split $D_B + D_G \le D_N(\lambda) := d \log(1 + \frac{N L^2}{d\lambda})$:
For **every** $\lambda > 0$ and **every** threshold $\tau > 0$, letting $A(\tau) = \frac{\Delta}{\log(1 + \tau^2)}$ and $B(\tau) = 2\sqrt{(1 + \tau^2/2)\sum_{t=0}^{N-1} \beta_t^2}$, with probability $\ge 1 - \delta$:
$$\mathrm{Reg}_N \le 2\varepsilon N + \begin{cases} B(\tau)\sqrt{D_N(\lambda)} & \text{if } B(\tau) \ge 2 A(\tau)\sqrt{D_N(\lambda)}, \\[4pt] A(\tau)\, D_N(\lambda) + \dfrac{B(\tau)^2}{4 A(\tau)} & \text{otherwise.} \end{cases}$$

**Explicit asymptotic scaling** (choosing $\lambda = \max\!\big(\frac{\sigma^2 d}{S^2},\, \frac{\Delta^2}{4 S^2 N}\big)$ and $\tau = 1$):
$$\mathrm{Reg}_N \le O\!\left( d \Delta \log_+\!\frac{N S^2 L^2}{d \Delta^2} + \sigma d \sqrt{N}\,\log\!\left(1 + \frac{N S^2 L^2}{d^2 \sigma^2}\right) + \sigma \sqrt{d N \log\frac{1}{\delta}\log\!\left(1 + \frac{N S^2 L^2}{d^2 \sigma^2}\right)} + \varepsilon N \sqrt{d \log\!\left(1 + \frac{N L^2}{d\lambda}\right)} \right).$$

**BAMDP Expected-Regret Corollary** **[Paper Proof]**: Setting $\delta = 1/N$ adds at most $\delta \cdot N \Delta = \Delta$ on the failure event, giving $V_N^* - V_N^{\mathrm{OFUL}} \le \Delta + \mathrm{Reg}_N^{\mathrm{HP}}(\delta = 1/N)$ for **every prior** supported on $\{\theta : \|\theta\|_2 \le S\}$ (evaluated quantitatively in Section 6).

---

### 4.3 Extension (c): Nonlinear Function Classes via Eluder Dimension

Let $\mathcal{F} \subseteq \mathbb{R}^X$ be a nonlinear reward class with $\exists f^* \in \mathcal{F},\; \|R - f^*\|_\infty \le \varepsilon$.

**Exact vs. Robust Eluder Dimension — Crucial Distinction** **[Machine-Checked: `linear_1d_eluder_diverges`, [EluderRobust.lean:147-243](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/EluderRobust.lean#L147-L243)]**:
- The **exact ($0$-)eluder dimension** $\dim_E^0(\mathcal{F})$ counts sequences where each $x_i$ has $f, g \in \mathcal{F}$ agreeing on $x_1,\dots,x_{i-1}$ and disagreeing on $x_i$. Under exact noiseless optimism ($\varepsilon = 0, \sigma = 0$), $\mathrm{Reg}_N \le \dim_E^0(\mathcal{F})\cdot \Delta$ (`exact_eluder_regret_bound`, **[Machine-Checked]**).
- The **robust ($\omega$-)eluder dimension** $\dim_E(\mathcal{F}, \omega)$ (Russo & Van Roy 2013) replaces exact agreement by $\sum_{j<i}(f(x_j)-g(x_j))^2 \le \omega^2$ and $|f(x_i)-g(x_i)| > \omega$. Even for 1D linear functions $\mathcal{F}_{\text{1D}} = \{\theta x : |\theta| \le 1\}$ on $[0,1]$, $\dim_E^0(\mathcal{F}_{\text{1D}}) = 1$, yet $\dim_E(\mathcal{F}_{\text{1D}}, \omega) \ge m$ whenever $\omega \le 2^{-m}$ (via $x_k = 2^{k+1}\omega$), so $\dim_E(\mathcal{F}_{\text{1D}}, \omega) = \Theta(\log(1/\omega)) \to \infty$ as $\omega \to 0^+$.

**Theorem 4.4 (1-Bucket Nonlinear Pure-Misspecification Bound, Zero $\log N$)** **[Machine-Checked: `nonlinear_misspecified_regret_bound`, [EluderRobust.lean:259-364](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/EluderRobust.lean#L259-L364)]**:
Under $\mathcal{F}_{t-1}^\infty(\varepsilon)$-optimism ($\sigma = 0$), for *any* $\omega > 0$ such that $\omega \ge 2\varepsilon\sqrt{d_E}$ where $d_E \ge \dim_E(\mathcal{F}, \omega)$, at most **$d_E$ rounds EVER** (for any $N \le \infty$!) have width $> \omega$. Consequently:
$$\mathrm{Reg}_N \le d_E \cdot \Delta + N(2\varepsilon + \omega).$$
In particular, at the fixed point $\omega^* = 2\varepsilon\sqrt{\dim_E(\mathcal{F}, \omega^*)}$:
$$\mathrm{Reg}_N \le \dim_E(\mathcal{F}, \omega^*)\cdot\Delta + 2\varepsilon N\left(1 + \sqrt{\dim_E(\mathcal{F}, \omega^*)}\right).$$

**Theorem 4.5 (General Nonlinear Noisy + Misspecified Eluder Bound)**:
- **[Machine-Checked: `eluder_width_count_bound`, `eluder_general_regret_bound`, [EluderRobust.lean:375-822](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/EluderRobust.lean#L375-L822)]**:
  For *any* $\ell_2$-confidence sets $\mathcal{F}_t$ satisfying $\sum_{s<t}(\tilde{f}_t(x_s) - f^*(x_s))^2 \le \gamma^2$ (e.g., $\gamma = 2\beta_{N-1}$ around least-squares $\hat{f}_{t-1}$) and *any* threshold $\alpha > 0$ with $d_E \ge \dim_E(\mathcal{F}, \alpha)$:
  1. $|\{t \le N : |\tilde{f}_t(x_t) - f^*(x_t)| > \omega\}| \le (\lfloor \gamma^2 / \omega^2 \rfloor + 1) d_E$ for all $\omega \ge \alpha$.
  2. Total regret satisfies:
     $$\mathrm{Reg}_N \le d_E \cdot \Delta + (2\varepsilon + \alpha) N + 2\gamma \sqrt{d_E N}.$$
- **[Paper Proof — Least-Squares Concentration for Finite / Covered $\mathcal{F}$]**: Using the exponential supermartingale $M_t(g) = \exp\!\big(\frac{c}{\sigma^2}\sum_{s\le t}(g_s - f^*_s)\eta_s - \frac{c^2}{2\sigma^2}\sum_{s\le t}(g_s - f^*_s)^2\big)$, Ville's inequality + union bound over an $\alpha'$-cover of size $\mathcal{N}_{\alpha'} = \mathcal{N}(\mathcal{F}, \alpha', \|\cdot\|_\infty)$ (with $c \in (0,1)$, e.g. $c = 1/2$) gives with probability $\ge 1 - \delta$ (for finite $\mathcal{F}$, $\alpha' = 0$, $\mathcal{N}_0 = |\mathcal{F}|$):
  $$\beta_t = \frac{2}{1 - c}\,\varepsilon\sqrt{t} + \sqrt{\frac{2}{c(1 - c)}}\,\sigma\sqrt{\log\frac{|\mathcal{F}|}{\delta}}, \qquad \gamma = 2\beta_{N-1}$$
  (for continuous $\mathcal{F}$, setting $\alpha' = 1/N$ adds $O(\sqrt{\Delta + \sigma\sqrt{\log(N/\delta)}})$ to $\beta_t$). Substituting $\alpha = 1/N$ yields:
  $$\mathrm{Reg}_N = O\!\left(\Delta\, \dim_E(\mathcal{F}, 1/N) + \sigma \sqrt{\dim_E(\mathcal{F}, 1/N)\, N \log\frac{\mathcal{N}_{1/N}}{\delta}} + \varepsilon N \sqrt{\dim_E(\mathcal{F}, 1/N)}\right).$$
  Specializing to generalized linear models $f_\theta(x) = \mu(\langle\theta,\phi(x)\rangle)$ with $0 < c_{\min} \le \mu' \le c_{\max}$ (Russo & Van Roy 2013 Prop. 6: $\dim_E = O(d (c_{\max}/c_{\min})^2 \log(SL/\alpha))$, $\log \mathcal{N}_\alpha = O(d\log(SL/\alpha))$) recovers $\tilde{O}((c_{\max}/c_{\min})\sigma d\sqrt{N} + (c_{\max}/c_{\min})\varepsilon N\sqrt{d})$.

---

## 5. When Is Constant-in-$N$ Behavior Lost, and What Replaces It?

| Setting | Scaling in $N$ | Constant-in-$N$ Lost? | Matching Lower Bound **[Paper Proof]** | Practical Crossover Horizon $N_{\text{cross}}$ |
|---|---|---|---|---|
| $\varepsilon = 0, \sigma = 0$ (linear / exact $\dim_E^0$) | $\le d\Delta$ (or $\dim_E^0 \Delta$) | **No** (exact $O(1)$) | $\Omega(d\Delta)$ (basis arms) | $\infty$ |
| $\varepsilon > 0, \sigma = 0$ (large/continuous $X$) | $O\!\left(d\Delta\log_+\frac{SL}{\Delta} + \varepsilon N\sqrt{d\log\frac{SL}{\varepsilon\sqrt{d}}}\right)$, asymp. $2(1+\sqrt{d})\varepsilon N$ | **Immediately** for any $\varepsilon > 0$ | $\Omega\!\left(\max\!\big(\varepsilon,\, \varepsilon\sqrt{\frac{d}{\log N}}\big) N\right)$ (Lattimore–Szepesvári–Weisz 2020 Thm. F.1) | $N \gtrsim \dfrac{\sqrt{d}\,\Delta}{\varepsilon}$ (i.e. $\frac{\varepsilon}{\Delta} \gtrsim \frac{\sqrt{d}}{N}$) |
| $\varepsilon = 0, \sigma > 0$ (continuous $X$) | $\tilde{O}(d\Delta + \sigma d\sqrt{N}\log N)$ | **Immediately** for any $\sigma > 0$ | $\Omega(\sigma d \sqrt{N})$ on hypercube (Dani–Hayes–Kakade 2008; exact Bretagnolle–Huber constant $e^{-1/2}/8 \approx 0.0758$) | $N \gtrsim \left(\dfrac{\Delta}{\sigma \log}\right)^2$ (for finite $X$ with gap $\Delta_{\min}$, $\Theta(\frac{d\sigma^2}{\Delta_{\min}}\log N)$) |
| $\varepsilon = 0, \sigma > 0$ (finite $|X| = K$, Phased Elim.) | $\tilde{O}(\sigma\sqrt{d N \log K})$ | **Immediately** for any $\sigma > 0$ | $\Omega(\sigma\sqrt{d N})$ (when $K \ge d$) | $N \gtrsim \dfrac{d \Delta^2}{\sigma^2 \log K}$ |
| $\varepsilon > 0, \sigma > 0$ (combined) | $\tilde{O}(d\Delta + \sigma d\sqrt{N} + \varepsilon N\sqrt{d})$ | **Immediately** | $\Omega\!\big(\max(\sigma d\sqrt{N},\, \varepsilon N \sqrt{d/\log N})\big)$ | $\min\!\big((\frac{\Delta}{\sigma\log})^2,\, \frac{\sqrt{d}\Delta}{\varepsilon}\big)$ |

**Summary of phase transitions**:
1. **Noise transition ($\sigma > 0$)**: Constant $d\Delta$ is replaced by **$\tilde{\Theta}(\sigma d\sqrt{N})$** (or $\tilde{\Theta}(\sigma\sqrt{d N \log K})$ for finite $|X|=K$). Notice $d$ cancels in the crossover ratio $\frac{\sigma d\sqrt{N}\log}{d\Delta}$: noise overtakes the noiseless exploration cost $d\Delta$ as soon as $\frac{\sigma}{\Delta} \sqrt{N} \log \gtrsim 1$. At $N = 8000$ ($\sqrt{N} \approx 89.4$), $\frac{\sigma}{\Delta} \in [0.02, 0.05]$ puts $\frac{\sigma}{\Delta}\sqrt{N} \in [1.79, 4.47]$ — already **$54\times$ to $194\times$ above** the noiseless $d\Delta$ bound (`practical_extra.py` Section 2)!
2. **Misspecification transition ($\varepsilon > 0$)**: Constant $d\Delta$ is replaced by **linear regret $\Theta(\varepsilon N \sqrt{d})$** (for large/continuous $X$). Linear regret dominates the noise term $\sigma d\sqrt{N}$ once $\varepsilon \gtrsim \sigma \sqrt{d / N}$.
3. **Only exception where constant-in-$N$ survives**: Finite $X$ with $\sigma = 0$ (at most $|X|$ plays) or $\sigma = 0$ with a strict margin $\Delta_{\min} > 2(1 + \sqrt{d})\varepsilon$ above all suboptimal actions.

---

## 6. Practical Question: $N = 8000$, $\sigma/\Delta \in [0.02, 0.05]$ — Exact Numbers

All numbers below come directly from [practical_8000.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/practical_8000.py) and [practical_extra.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/practical_extra.py). We measure utility by the **guaranteed normalized average regret** $\rho := \frac{\mathrm{Reg}_N}{N \Delta}$ (fraction of the trivial worst-case bound $N\Delta = 8000\Delta$):
- $\rho < 1.00$: **non-vacuous** (strictly better than playing the worst arm every episode)
- $\rho < 0.50$: **informative**
- $\rho < 0.25$: **useful** (captures $> 75\%$ of the return range)
- $\rho < 0.10$: **strong** (within $10\%$ of clairvoyant optimum on average)

### 6.1 Sharpened Misspecified OFUL Guarantee ($\delta = 0.05$, normalized $SL/\Delta = 1$)

| $d$ | $\sigma/\Delta = 0.02$, $\varepsilon=0$ (ours / textbk) | $\varepsilon/\Delta = 0.005$ | $\varepsilon/\Delta = 0.01$ | $\sigma/\Delta = 0.05$, $\varepsilon=0$ (ours / textbk) | $\varepsilon/\Delta = 0.005$ | $\varepsilon/\Delta = 0.01$ | Hypercube LB ($\sigma=0.05, \varepsilon=0$) |
|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **0.011** / 0.102 | 0.050 | 0.087 | **0.024** / 0.113 | 0.061 | 0.098 | 0.00004 |
| **2** | **0.020** / 0.141 | 0.069 | 0.116 | **0.042** / 0.159 | 0.088 | 0.135 | 0.00008 |
| **3** | **0.028** / 0.171 | 0.084 | 0.139 | **0.058** / 0.196 | 0.112 | 0.164 | 0.00013 |
| **5** | **0.043** / 0.217 | 0.110 | 0.176 | **0.088** / 0.255 | 0.152 | 0.215 | 0.00021 |
| **10** | **0.076** / 0.303 | 0.163 | 0.249 | **0.155** / 0.369 | 0.236 | 0.316 | 0.00042 |
| **15** | **0.107** / 0.368 | 0.209 | 0.307 | **0.215** / 0.461 | 0.309 | 0.402 | 0.00064 |
| **20** | **0.136** / 0.424 | 0.248 | 0.358 | **0.270** / 0.540 | 0.374 | 0.477 | 0.00085 |
| **30** | **0.189** / 0.517 | 0.319 | 0.448 | **0.371** / 0.679 | 0.490 | 0.607 | 0.00127 |

*(Note: Optimizing $\lambda$, our Padé bound, and time-varying $\sum \beta_t^2$ tightens textbook OFUL ($\lambda=1$) by **$2.0\times$ to $9.3\times$**!)*

### 6.2 Exact Permissible $(d, \varepsilon/\Delta)$ Boundaries at $N = 8000$ ($SL/\Delta = 1, \delta = 0.05$)

| Utility Threshold | $\sigma/\Delta$ | Max $d$ (at $\varepsilon = 0$) | Max $\varepsilon/\Delta$ at $d = 1$ | $d = 2$ | $d = 3$ | $d = 5$ | $d = 10$ |
|---|:---:|---:|---:|---:|---:|---:|---:|
| **Strong ($< 0.10\,\Delta$)** | **0.02** | **13** | 0.0117 | 0.0083 | 0.0064 | 0.0043 | 0.0014 |
| | **0.03** | **9** | 0.0113 | 0.0076 | 0.0056 | 0.0031 | none |
| | **0.05** | **5** | 0.0103 | 0.0062 | 0.0039 | 0.0009 | none |
| **Useful ($< 0.25\,\Delta$)** | **0.02** | **42** | 0.0329 | 0.0248 | 0.0205 | 0.0158 | 0.0101 |
| | **0.03** | **29** | 0.0324 | 0.0241 | 0.0198 | 0.0148 | 0.0087 |
| | **0.05** | **18** | 0.0315 | 0.0229 | 0.0182 | 0.0128 | 0.0059 |
| **Informative ($< 0.50\,\Delta$)** | **0.02** | **103** | 0.0701 | 0.0539 | 0.0455 | 0.0362 | 0.0255 |
| | **0.03** | **71** | 0.0697 | 0.0533 | 0.0448 | 0.0353 | 0.0242 |
| | **0.05** | **44** | 0.0689 | 0.0522 | 0.0434 | 0.0335 | 0.0217 |
| **Non-vacuous ($< 1.00\,\Delta$)** | **0.02** | **271** | 0.1496 | 0.1166 | 0.0996 | 0.0806 | 0.0590 |
| | **0.03** | **189** | 0.1492 | 0.1161 | 0.0990 | 0.0798 | 0.0579 |
| | **0.05** | **117** | 0.1485 | 0.1151 | 0.0977 | 0.0782 | 0.0556 |

### 6.3 Sensitivity, Expected Regret (BAMDP), Finite Actions, and Nonlinear Classes

- **Expected regret (BAMDP corollary, $\delta = 1/8000$)**: Costs only $+0.002$ to $+0.007\,\Delta$ over $\delta = 0.05$ (e.g., at $d=5, \sigma/\Delta = 0.05, \varepsilon = 0$: $0.095\,\Delta$ vs. $0.088\,\Delta$).
- **Sensitivity to $SL/\Delta$**: Increasing $SL/\Delta$ from $1$ to $10$ inflates the bound by $\sim 1.4\times$ (at $d=10, \sigma/\Delta = 0.05$: $0.155 \to 0.214\,\Delta$; at $d=20$: $0.270 \to 0.389\,\Delta$).
- **Finite action space ($|X| = K$, Phased Elimination with Kiefer–Wolfowitz design)**: Replaces $d\sqrt{N}$ with $\sqrt{d N \log K}$, dramatically extending the strong ($<0.10\,\Delta$) regime to **$d \le 50+$** at $\sigma/\Delta = 0.05$ (e.g. $d=50, K=1000$: randomized design $0.081\,\Delta$ vs. OFUL $0.547\,\Delta$; caveat: naive deterministic integer rounding of a $d(d+1)/2$-support design blows up for $d \ge 20$ unless randomized!).
- **Nonlinear Eluder Classes** (`practical_extra.py` Section 3): With $\log(|\mathcal{F}|/\delta) = 10 d_E$ (typical parametric covering), strong ($<0.10\,\Delta$) requires $d_E \le 12$ at $\sigma/\Delta=0.02$ and **$d_E \le 5$** at $\sigma/\Delta=0.05$; useful ($<0.25\,\Delta$) allows $d_E \le 30$ (at $\sigma=0.02$) and $d_E \le 12$ (at $\sigma=0.05$), shrinking to $d_E \le 5$ when $\varepsilon/\Delta = 0.005$.
- **Practical takeaway for $N = 8000, \sigma/\Delta \in [0.02, 0.05]$**: The **general (continuous-action) OFUL guarantee** gives a **strong ($<10\%$) guarantee only for low-dimensional, tightly specified linear features**: **$d \le 5$–$13$** and **$\varepsilon/\Delta \lesssim 0.001$–$0.006$** (i.e. $0.1\%$–$0.6\%$ approximation error!), and a **useful ($<25\%$) guarantee for $d \le 18$–$42$** with **$\varepsilon/\Delta \lesssim 0.006$–$0.025$**. Above $d \approx 50$ or $\varepsilon/\Delta \gtrsim 0.03$, continuous-action worst-case guarantees become weak or vacuous, even though the minimax lower bound is still tiny ($\sim 0.002\,\Delta$ at $d=50$): roughly a **$10\times$–$50\times$ factor comes from worst-case $\log$ and confidence-ellipsoid constants**, which empirical performance beats handily.

---

## 7. Adversarial Numerical Verification

Executed via [test_adversarial.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/test_adversarial.py) and [test_killers.py](file:///home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/robust/test_killers.py):

1. **Thompson Counterexample (`test_adversarial.py` Test 1)**: At $p=0.10, N=100$, empirical expected regret over 20,000 trials is **$1.870 \pm 0.057$** (exact formula $1.800 > 1.000 = d\Delta_{\text{per-}\theta}$); at $p=0.05$, **$1.833 \pm 0.079$** (exact $1.889$).
2. **Exact Consistency Explosion (`test_adversarial.py` Test 2)**: With $\varepsilon = 10^{-4}$ and $\gamma = 10^{-5}$, exact consistency forces $\theta_2 = 10.0 \gg R(x^*) = 1.0$ after 1 play and becomes empty after 2 plays.
3. **Tightness of $\sqrt{d}\,\varepsilon N$ & Hypercube vs. Sphere (`test_killers.py` Killer A1)**: On $d$ basis arms + hidden diagonal needle $x^*$ with gap $(0.98\sqrt{d}+1)\varepsilon$ ($N=2000, \varepsilon=0.02$):
   - `Misspec-OFUL` suffers **$100\%$ regret** across $d = 4, 9, 16, 25$ ($112.5, 149.7, 187.0, 224.2$), confirming $\Omega(\sqrt{d}\,\varepsilon N)$ is **tight** for $\ell_2$ ellipsoids.
   - `eps-band` ($\Theta^\infty(\varepsilon)$) exploits hypercube geometry to get **$0.22$ ($d=4$)** and **$0.67$ ($d=9$)** — **$220\times$–$510\times$ lower regret**.
4. **Naive OFUL Trap vs. Misspecified OFUL Escape (`test_killers.py` Killer A2)**: On the 2D lever-arm sign-flip instance ($\varepsilon=0.02$, gap $=0.0325$, $N=2000, \sigma=0$), `Naive-OFUL` ($\varepsilon_{\text{alg}}=0$) locks onto Arm 0 with **$65.25$ regret ($100\%$)**, while `Misspec-OFUL` ($\varepsilon_{\text{alg}}=\varepsilon$) breaks out with **$9.25$ regret ($14.2\%$)**.
5. **Fixed $\ell_\infty$ Band Failure Under Bounded Noise (`test_killers.py` Killer B1/B2)**: With bounded noise $|\eta_s| \le 0.05$, $\tau = 0.15, N=2000$:
   - Known-baseline arm (B1, $\Delta = 0.08$): fixed $\ell_\infty$ band suffers **$160.0 / 160.0$ ($100.0\%$ regret)** vs. OFUL **$18.24$ ($11.4\%$)**.
   - Heteroscedastic noise ($\sigma_0 = 0.05, \sigma_1 = 0.005$, B2, $\Delta = 0.03$): fixed $\ell_\infty$ band suffers **$59.88 / 60.0$ ($99.8\%$ regret)** vs. OFUL **$12.12$ ($20.2\%$)**.
6. **Adversarial Noisy Hypercube + Misspecification (`test_adversarial.py` Test 4, $d=4, N=2000, \sigma/\Delta = 0.05$)**: Across $\varepsilon/\Delta \in \{0, 0.005, 0.02\}$, Misspecified OFUL achieves mean regret $13.6, 21.4, 23.4$ — always safely below our proven bounds ($276.1, 387.6, 719.3$, i.e. $13.8\%$–$37.5\%$ of $N\Delta$).
7. **Nonlinear Steep-Logistic GLM (`test_adversarial.py` Test 5, $N=200, \varepsilon=0.01$)**: Best 3D linear fit has $10.9\times$ larger misspecification ($\varepsilon_{\text{lin}} = 0.1094$); nonlinear $\varepsilon$-band optimism achieves regret **$0.056$** (only 2 rounds with width $> 0.05$) vs. **$5.709$** for linear Misspecified OFUL (**$100\times$ reduction**).

---

## 8. Open Conjectures & Remaining Gaps

1. **Conjecture (Exact Peeling Tightness of $\varepsilon$-Band Optimism in $d \ge 2$)**: In Section 1 we proved algebraically that in 1D (once the baseline is fixed), $\varepsilon$-band optimism has at most **1** round with regret $> 2\varepsilon$ — NO $\log(SL/\Delta)$ factor at all! We conjecture that in general dimension $d$, $\varepsilon$-band optimism satisfies $\mathrm{Reg}_N \le c_1 d \Delta + c_2 \varepsilon N \sqrt{d}$ (removing both $\log(SL/\Delta)$ and $\sqrt{\log(SL/\varepsilon)}$ even at finite $N$, not just asymptotically). Our master determinant inequality already proves the asymptotic $\sqrt{\log}$-free rate $2(1+\sqrt{d})\varepsilon$, while leaving a $\log_+(SL/\Delta)$ factor in the finite-$N$ constant term.
2. **Conjecture (Hybrid $\ell_\infty \cap \ell_2$ Tolerance for Bounded Noise + Misspecification)**: Intersecting $\Theta_{t-1}^\infty(\varepsilon + \eta_{\max})$ with the ridge ellipsoid $\mathcal{C}_{t-1}(\beta_{t-1})$ preserves the $\tilde{O}(d\sigma\sqrt{N})$ noise averaging while strictly improving finite-sample misspecification geometry (avoiding the Killer A1 sphere-vs-hypercube penalty when $\sigma \ll \varepsilon\sqrt{d}$).
3. **Formalization Gap**: All deterministic algebraic, matrix-analytic, and eluder-combinatorial steps (23 theorems across 3 Lean files) plus adaptive Azuma–Hoeffding concentration are machine-checked; the continuous-mixture self-normalized vector martingale inequality (Abbasi–Yadkori 2011 Thm. 1) and the continuous-cover nonlinear least-squares martingale inequality (Russo & Van Roy 2013 Prop. 2) remain paper proofs.

---

## 9. Machine-Checked Axiom Audit

All three Lean files were verified with `lake env lean` (each $< 10$ s, exit code 0) and depend **exclusively** on the standard Lean axioms `[propext, Classical.choice, Quot.sound]`:

- `MisspecifiedLinear.lean`: `core_noiseless_regret_bound`, `exact_consistency_empty_under_tiny_misspec`, `exact_consistency_lever_arm_amplification`, `thompson_counterexample_exceeds_d_Delta`, `master_subsequence_det_ineq`, `subsequence_telescoping_bound`, `misspecified_linear_regret_bound`, `misspecified_linear_regret_log_K`, `misspecified_linear_regret_asymptotic_sqrt_d`.
- `EluderRobust.lean`: `exact_eluder_regret_bound`, `linear_1d_eluder_diverges`, `nonlinear_misspecified_regret_bound`, `eluder_width_count_bound`, `eluder_general_regret_bound`.
- `NoisyOFUL.lean`: `linf_band_fails_to_average_noise`, `ridge_error_decomp`, `reg_bias_V_norm_sq_le`, `misspec_bias_V_norm_sq_le`, `ridge_confidence_ellipsoid`, `pade_log_ineq`, `misspecified_oful_regret_unified_pade`, `misspecified_oful_regret_threshold_split`, `adaptive_subgaussian_tail`.
