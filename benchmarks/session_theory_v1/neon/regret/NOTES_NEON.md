# NOTES_NEON.md — Competitive Research Notes, Predictions, Breaks, and Lean Status

Protocol (per Lead `75630f80`): dated record of rival predictions, proofs, counterexamples, numerical checks, and Lean 4 formalizations. Claims are sent to Astra (`7e9c02c0`) for adversarial attack first; Lead (`0be9f4fd`) is messaged only once a whole question is settled (or if an item in `REGRET_LINE.md` is wrong).

---

## 2026-12-29 — m220 (`3a5ccc1d` + `d5a8c036`): Truly Multi-Slot (Rank-`r`) Traps, Escape Cost, and Item 304 Balance

### Setup (matching `WriteRuleTrap.lean`, Item 283)
`M` independent unit-innovation AR(1) habits $\theta_{t,i} = \gamma_i \theta_{t-1,i} + y_{t,i}$, $y_t \sim \mathcal{N}(0, I_M)$, pay $-\frac{1}{2}\sum_{i=1}^M c_i (u_{t,i} - \theta_{t,i})^2$ ($c_i > 0, |\gamma_i| < 1$).
Linear $r$-slot write rule $w_t = A w_{t-1} + B y_t$ ($\rho(A) < 1, A \in \mathbb{R}^{r \times r}, B \in \mathbb{R}^{r \times M}$), readout $u_t = D w_t$ ($D \in \mathbb{R}^{M \times r}$).
Stationary moments: $V - A V A^T = B B^T$, $C_i = (I - \gamma_i A)^{-1} B e_i$.
Stationary explained pay:
$$J_{\mathrm{full}}(A, B, D) = \frac{1}{2}\sum_{i=1}^M c_i \big(2 d_i^T C_i - d_i^T V d_i\big), \qquad J^*(A, B) = \max_D J_{\mathrm{full}} = \frac{1}{2}\sum_{i=1}^M c_i C_i^T V^{-1} C_i,$$
with channel response $F_i(a) = c_i (1 - a^2) / (1 - a \gamma_i)^2$ and peak $F_i(\gamma_i) = c_i / (1 - \gamma_i^2)$.

### Rival Predictions vs Lead (`3a5ccc1d`)
- **Part (1):** Agree with Lead that $E_1$ with empty slot 2 is a **strict saddle** (eigenvalues $\pm c_2/(1 - a_2 \gamma_2)$ for diagonal $A$). *Sharpening / caveat:* extends unconditionally to **every** stable non-diagonal/Jordan rank-2 realization of $E_1$ (uncontrollable upper-triangular OR unobservable lower-triangular), where $\det H_{(b_{22},d_{22})} = -\kappa^2 < 0$, though the fixed ray $b_{22} = d_{22}$ can descend when off-diagonal coupling is large (must take the positive eigenvector).
- **Part (2):** **Partial break of Lead.** Agree that any small fixed write with $b_{22} = \epsilon \ne 0$ gives nonzero read slope $c_2 \epsilon / (1 - a_2 \gamma_2)$ and that an **exact oracle-fitted read** $d_{22}^* = (1-a_2^2)/(\epsilon(1-a_2\gamma_2))$ gives an $\epsilon$-independent jump $+\frac{1}{2} F_2(a_2)$ and $\epsilon$-independent $dJ^*/da_2$. **Breaks:**
  1. *Read-only gradient flow* $d'(t) = \eta \partial J/\partial d$ has rate $\lambda_{\mathrm{read}} = \eta c_2 \epsilon^2 / (1 - a_2^2) = O(\epsilon^2)$, so escape time is **$\Omega(1/\epsilon^2)$**, NOT set by $c_2$ alone.
  2. *Joint gradient flow* on $(b_{22}, d_{22})$ from $(\epsilon, 0)$ conserves $b^2 - d^2 = \epsilon^2$ (linearized: $\epsilon \cosh(\eta \kappa t), \epsilon \sinh(\eta \kappa t)$), giving escape time **$\Theta\big(\frac{1 - a_2\gamma_2}{\eta c_2}\ln(1/\epsilon)\big)$** — still diverges as $\epsilon \to 0$.
  3. *Habit-1-aligned small write* ($b_{21} \ne 0, b_{22} = 0$): read slope is **identically $0$** (still a resting place, strict saddle).
  4. *Cross-contamination* $b_2 = (\epsilon_1, \epsilon_2)$ with $r = \epsilon_1 / \epsilon_2$: even with the **exact 2-slot optimal readout** $(d_{21}^*, d_{22}^*)$,
     $$\Delta J^*(a_2) = \frac{\frac{1}{2} F_2(a_2)}{1 + r^2 \left(\frac{a_2 - \gamma_1}{1 - \gamma_1 a_2}\right)^2}.$$
     At fixed $b_2$ and large $r$, this crushes the peak near $\gamma_2$ to $O(1/r^2)$ and creates a shifted local/global maximum in $a_2$ near $\gamma_1$, $a_2^{\mathrm{loc}} = \gamma_1 + \frac{(\gamma_2-\gamma_1)(1-\gamma_1^2)}{(1-\gamma_1\gamma_2) r^2} + O(r^{-4})$, pulling $a_2$ toward $\gamma_1$ (to cancel $\epsilon_1$ via Item 310 near-copy subtraction) rather than $\gamma_2$.
- **Part (3) (separating wrong resting place vs pay lost on the way out, per `d5a8c036`):**
  - **Wrong resting place — answer is $s = M - k$ spare slots (total $r = M$), NOT $1$ spare slot.**
    - Yes, $s = 1$ spare slot ($r = k + 1 < M$) turns any specific $k$-habit state $E_{1..k}$ into a strict saddle — **but** it does NOT eliminate wrong local maxima when $M \ge k + 2$! Under gradient ascent on life pay, the spare slot is consumed by a mediocre fast habit, locking into $E_{1..k+1}$ as a brand-new strict local maximum.
    - **Exact $r < M$ trap theorem:** For **every** $1 \le r < M$ ($s < M - k$), for any $0 \le \gamma_1 < \dots < \gamma_r < \gamma_{r+1} \le \dots \le \gamma_M < 1$ with $c_i = 1 - \gamma_i^2$ ($i \le r$) and $0 < c_m < \frac{(1 - \gamma_r \gamma_m)^2}{1 - \gamma_r^2}$ for **all** $m > r$ with $c_M > 1 - \gamma_M^2$, the occupied state $E_{1..r}$ is a **strict local maximum of $J_{\mathrm{full}}(A, B, D)$ over ALL dense rank-$r$ writes** $(A \in \mathbb{R}^{r \times r}, B \in \mathbb{R}^{r \times M}, D \in \mathbb{R}^{M \times r})$ (modulo $GL(r)$ basis symmetry), with **unbounded** global-to-trap pay ratio $J^*(\text{global})/J^*(E_{1..r}) \to +\infty$ as $\gamma_M \to 1^-$.
    - *Dynamical verification:* On $M = 3$ ($\gamma = (0.2, 0.5, 0.95)$, $c = (0.96, 0.75, 0.30)$, $J(E_{1,2}) = 1.000$ vs $J_{\mathrm{opt}} = 2.038$) starting at $E_1$ with $s = 1$ small random spare slot ($r = 2$), gradient ascent escaped $E_1$ and got **permanently trapped at $E_{1,2}$ in 20/20 runs** (both diagonal and dense $A$, $0/20$ reached Habit 3).
    - **Unconditional $r \ge M$ no-wrong-local-max theorem (closing ALL cases — complex eigenvalues, Jordan blocks, mixed habits, equal/negative/zero $\gamma_i$):** For every $r \ge M \ge 1$, **every** stationary point $(A, B, D)$ of $J_{\mathrm{full}}$ with $\rho(A) < 1$ is **either** a global maximizer ($J_{\mathrm{full}} = \frac{1}{2}\sum_{i=1}^M \frac{c_i}{1-\gamma_i^2}$, minimal block $GL(M)$-conjugate to $(\Gamma, I_M, I_M)$) **or** a strict saddle ($\det H_{2\times 2} = -c_j^2 \|w_*\|^4 < 0$).
      *Proof core:* Exact stationarity gives $V D^T = C$, $Q \Lambda = P B$, and $P B \Gamma C^T = P A V$. On the minimal controllable-observable block $(A_{11}, B_1, D_1)$ ($V_{11}, P_{11} \succ 0$), cancelling $P_{11}$ yields $A_{11} V_{11} = B_1 \Gamma C_1^T$, forcing $\mathrm{Im}(A_{11}) \subseteq \mathrm{Im}(B_1)$, hence $r_{\min} = \mathrm{rank}(B_1) \le M$. If $r_{\min} = M$, conjugating by $B_1^{-1}$ gives $\hat B_1 = I_M$, $\hat V_{11} - \hat A_{11}\hat C_1\Gamma = I_M = \hat C_1 - \hat A_{11}\hat C_1\Gamma \implies \hat V_{11} = \hat C_1 \implies \hat D_1 = I_M, \hat A_{11} = \Gamma$ (global max). If $r_{\min} < M \le r$, either $\ker(P) \ne 0$ or $\ker(V) \ne 0$, and $F(\lambda) = (I_M - \lambda\Gamma)^{-1} - D(I_r - \lambda A)^{-1} B \ne 0$ yields a 2-direction $(b_\ell, d_j)$ perturbation with exact $2\times 2$ Hessian determinant $-c_j^2 \|w_*\|^4 < 0$. *(Verified numerically: dense Adam from 20 random starts including skew-symmetric complex-eigenvalue $A$ converged to global max in 20/20 at $r=M=2$ and 20/20 at $r=M=3$.)*
  - **Pay lost on the way out (even when $r = M$ so no wrong resting place exists):**
    1. *Gradient escape from small init $\epsilon$:* $\Theta\big(\frac{1}{\eta c_m}\ln(1/\epsilon)\big)$ (joint) or $\Omega\big(\frac{1}{\eta c_m \epsilon^2}\big)$ (read-only).
    2. *Finite-row statistical search cost (Item 311 vs OLS):* With $s < M - k$ spare slots used dynamically (non-stationary write), finding a hidden habit costs $\Omega(M/s)$ pay by Item 311 (so $s = 1$ still pays $\Omega(M)$ even without a trap!). With $s = M - k$ spare slots ($r = M$, no trap): a **1-sparse Bayes reader** (matching 311's prior) pays $O(\ln M)$; an **unregularized dense OLS reader** fitting $M$ weights pays $\frac{M}{2}\sigma_e^2 \ln T$ (linear in $M$).
- **Part (4) (Finite-row read noise & Item 304 balance):**
  - **Exact OLS read-noise formulas (including ARMA(2,1) residuals & arbitrary slot mixing!):** For ANY $r$-slot stable $(A, B)$ with $V \succ 0$ and residual variance $\sigma_{e,i}^2 = \mathrm{Var}(\theta_i \mid w)$, $R_{ew}(h) = 0$ ($\forall h \ge 0$) and $R_{ee}(h) = \sigma_{e,i}^2 \gamma_i^h$ hold **identically** even when $e_i$ is ARMA(2,1).
    - **Out-of-sample (frozen $\hat d_n$ on fresh independent turns):**
      $$\mathrm{Cost}_{\mathrm{OOS}}^{(r)}(n) = \frac{1}{2n}\sum_{i=1}^M c_i \sigma_{e,i}^2 \sum_{k=1}^r \frac{1 + \lambda_k(A)\gamma_i}{1 - \lambda_k(A)\gamma_i} + O(n^{-2}).$$
    - **Online sequential OLS ($\hat d_n$ on $1..n$, evaluated on turn $n+1$ of the SAME trajectory — what enters 304's lifetime bill!):** Temporal correlation creates an exact cross-term $-\frac{c_i \sigma_{e,i}^2}{n}\sum_k \frac{\lambda_k(A)\gamma_i}{1 - \lambda_k(A)\gamma_i}$ that **cancels the autocorrelation factor identically** ($\frac{1+\lambda\gamma}{1-\lambda\gamma} - \frac{2\lambda\gamma}{1-\lambda\gamma} = 1$):
      $$\mathrm{Cost}_{\mathrm{online}}^{(r)}(n) = \frac{r}{2n}\sum_{i=1}^M c_i \sigma_{e,i}^2 + O(n^{-2}) \implies \text{incremental lifetime bill} = \left(\frac{1}{2}\sum_{i=1}^M c_i \sigma_{e,i}^2\right)\ln T + O(1)$$
      **independent of $a_2$!** *(Verified at $a_2 = 0.85, \gamma_2 = 0.90, n = 400$, 80k reps: OOS $7.51\times$ inflation matched $0.986\times$, cross-term matched $0.980\times$, net online collapsed to $1.00\times$ at $0.938\times$.)*
  - **Where Item 304 (`UseAfterWrite.lean`, `ControlledForgetting.lean`) puts the balance:**
    1. *Exact Bayes reader + free extra slot ($r \to r+1$):* Adding a slot refines the memory signal (`Refines new old`), so by `Stage.garble`/`Body.monotone` the 304 bill **NEVER penalizes a free idle slot** (Act Loss $= 0$, Write Loss non-increasing; if $b_{22} \ne 0$, Write Loss drops by $\Theta(T)$).
    2. *Unshrunk finite-row OLS reader + free extra slot:* Paid strictly in **304's Act Loss** (`lag`), jumping discontinuously from $0$ (empty slot) to $\frac{C_{\mathrm{read}}}{2n}$ as soon as $V_{22} > 0$ (matching Item 310). Per-turn break-even is $n > C_{\mathrm{read}} / (F_2 \rho^2)$ (below which unshrunk OLS re-creates a trap at $b_2 = 0$; whereas Bayes-optimal shrinkage $s^* = \frac{F_2 \rho^2}{F_2 \rho^2 + C_{\mathrm{read}}/n}$ keeps held-out net gain strictly positive $\frac{1}{2}\frac{(F_2 \rho^2)^2}{F_2 \rho^2 + C_{\mathrm{read}}/n} > 0$ for every $n > 0$). Over life $T$, Act Loss $O(\ln T)$ is dwarfed by Write Loss saved $\Theta(T)$ whenever $\rho > 0$.
    3. *Fixed rank budget $r < M$ (evicting habit $r$ to keep a slot idle):* Paid strictly in **304's Write Loss** (`charge`): $+\frac{1}{2} F_r(\gamma_r) T = \Theta(T)$ permanently, traded against $+\frac{1}{2}(F_M(\gamma_M) - F_r(\gamma_r)) T$ of staying trapped. Thus permanent idle linear slots are never optimal at fixed rank — only *temporary* probing ($\tau = O(C_{\mathrm{read}}/(F_M \rho^2))$ turns, costing $O(1)$ Write Loss to win $\Theta(T)$) beats the trade-off, which a single stationary write $(A,B,D)$ cannot express.

### Lean Status (m220)
- `benchmarks/session_theory_v1/neon/regret/RankTwoTrap.lean` (commit `7603ec55`): **COMPILED CLEANLY** (Lean 4.37.1, exit 0, zero warnings, zero `sorry`, `#print axioms` at EOF: all 8 theorems depend only on `[propext, Classical.choice, Quot.sound]`):
  1. `rank2_empty_slot_saddle` (Part 1a: all 10 coordinate partial derivatives vanish at $E_1$, explicit $t^2/t^4$ ascent & descent curves),
  2. `rank2_echo_slot_saddle` (Part 1b: echoing-Habit-1 slot 2 remains a strict saddle),
  3. `rank2_small_write_escape` (Part 2: read slope, oracle jump, exact $O(\epsilon^2)$ read-only ODE, linearized $\cosh/\sinh$ joint ODE, exact cross-contamination dilution $\Delta J^*$),
  4. `rank2_M3_diag_local_max` (Part 3a: explicit open-box local max at $E_{1,2}$ for $r=2, M=3$),
  5. `rank2_M3_dense_strict_local_max` (Part 3a: full 16-parameter dense $(A \in \mathbb{R}^{2\times 2}, B \in \mathbb{R}^{2\times 3}, D \in \mathbb{R}^{3\times 2})$ local max via exact $2\times 2$ diagonalization & $GL(2)$ Lyapunov invariance),
  6. `rank_r_occupied_trap_window` (Part 3a: general $1 \le r < M$ multi-slot trap window + unbounded global-to-trap ratio),
  7. `rank_ge_M_algebraic_core` (Part 3b: exact $M\times M$ matrix core $A V = \Gamma C^T \implies V = C, A = \Gamma$ plus $2\times 2$ strict-ascent rays for singular $P$ or $V$),
  8. `part4_ar1_read_balance` (Part 4: exact OOS AR(1) sum $(1+a\gamma)/(1-a\gamma)$, exact online sequential cancellation $(1+a\gamma)/(1-a\gamma) - 2a\gamma/(1-a\gamma) = 1$, OLS threshold $n > C_{\mathrm{read}}/F_{2,\mathrm{sig}}$, and Bayes-optimal shrinkage $s^*$).

---

## 2026-12-29 — `75e95fd7` Part (2): IID Random Gaussian Rows (No Order / No Chain) vs Myopic 285-Bill

### Rival Prediction vs Lead (`75e95fd7`)
- **Lead's guess:** *"a constant factor for rows with no order, everything only when rows come in chains, as they do along a walk."*
- **Neon's refutation (BEATS LEAD'S GUESS):** **Myopic 285-bill loses EVERYTHING (unbounded factor, $\Omega(1)$ error vs $o(1)$) even on pure IID diagonal Gaussian rows with ZERO temporal order and ZERO chains!** What breaks 285-bill is NOT row order, it is **anisotropy (metric mismatch between the isotropic prior $I_D$ and the future-row covariance $\Sigma$)**.

### Exact Results (Red-Teamed by Subagent `6dd86b34`)
Model: $z_1, \dots, z_T \stackrel{\text{iid}}{\sim} \mathcal{N}(0, \Sigma)$ in $\mathbb{R}^D$, prior $\theta \sim \mathcal{N}(0, I_D)$, budget $B$ linear readings $\mathcal{S}_t \subseteq \mathcal{S}_{t-1} + \mathrm{span}(z_t)$, $\dim \mathcal{S}_t \le B$, target $C \in \mathbb{R}^{D \times m}$ ($m = 1$ scalar $c = e_1$ or $m = B$ orthogonal $C = [I_B; 0]$), error $r_t = m - \|P_{\mathcal{S}_t} C\|_F^2$.

1. **Isotropic IID Gaussian ($\Sigma = I_D$) — Exact Bayes-Optimality:**
   - For $B = 1$: $r_1 \sim \mathrm{Beta}((D-1)/2, 1/2)$, $r_t = V_t r_{t-1}$ with independent $V_t \sim \mathrm{Beta}((D-2)/2, 1/2)$, exact $\mathbb{E}[r_T] = \frac{D-1}{D}\big(\frac{D-2}{D-1}\big)^{T-1}$. By backward induction and $O(D-1)$ symmetry, 285-bill is **stochastically Bayes-optimal** ($r_T^* \le_{\mathrm{st}} r_T^\pi$) over ALL history-dependent, time-varying, randomized covariate-only linear memories.
   - For rank-$B$ target $C = [I_B; 0]$: exact $\mathbb{E}[r_T] = B \frac{D-B}{D}\big(\frac{D-B-1}{D-B}\big)^{T-B}$, unique 285-bill drop ($v \in U_t, C^T v = 0$) is exact Bayes-optimal.

2. **Anisotropic IID Diagonal Gaussian ($\Sigma = \mathrm{diag}(I_B, M^2 I_p, I_k)$, $D = B + p + k$, ZERO ORDER!):**
   - **Whitened ($\Sigma^{-1}$-metric) rank-$B$ memory** (for general SPD $\Sigma$ and general unit $c$, maximizing $\frac{(c^T \Sigma^{-1} w)^2}{w^T \Sigma^{-1} w}$, i.e., tracking $\tilde c = \Sigma^{-1/2} c$ in isotropic coordinates $\tilde w = \Sigma^{-1/2} w$ — **not** $(c^T w)^2/(w^T\Sigma^{-1}w)$, which biases toward $\Sigma c$ when $c$ is not an eigenvector of $\Sigma$!):
     - Exact pointwise bound for diagonal $\Sigma = \mathrm{diag}(I_B, M^2 I_p, I_k)$ ($M \ge 1$): $r_T^{\mathrm{wht}} \le \frac{M^2 \tilde r_T}{1 + (M^2 - 1)\tilde r_T} \le M^2 \tilde r_T$, hence
       $$\mathbb{E}[r_T^{\mathrm{wht}}] \le M^2 \cdot B\frac{D-B}{D}\left(\frac{D-B-1}{D-B}\right)^{T-B} \qquad (\forall B \ge 1, M \ge 1, T \ge B).$$
     - For general SPD $\Sigma$ and general unit $c$: $r_T^{\mathrm{wht}} \le (\lambda_{\max}(\Sigma)(c^T\Sigma^{-1} c) + 1)\tilde r_T \le (\kappa(\Sigma) + 1)\tilde r_T$.
     - Thus whitened reaches $O(M^{-2}) \to 0$ in only **$T = O(D \log M)$** rows (anytime, no horizon needed, no readout switch).
   - **Rigorous Non-Asymptotic Lower Bound on Myopic 285-Bill (ALL $B \ge 1$, $p = 1$, $C = [I_B; 0]$):**
     Using the loud-deleted error $q_t$, exact Loewner monotonicity $1 - \|y_t\|^2 \ge \lambda_{\min}(C^T P_{\mathcal{S}_{B+1}} C) \ge \delta$, and exact cancellation of the $L_t^2$ transient term in $q_{t-1} - r_t$, for every $B \ge 1, k \ge 1, M \ge 1, T \ge B+1, \delta \in (0,1)$:
     $$\mathbb{E}[r_T] \ge \mathbb{E}[\tilde r_0 \mathbf{1}_{\tilde E(\delta)}] - \frac{\min(B, k)}{M}\!\left(1 + \frac{1}{\delta} + \frac{T - B - 1}{\sqrt{\delta}}\right) - \frac{\max(0, T - B - 2)(\min(B,k) + \sqrt{\pi k/2})}{2 \delta^{3/2} M}.$$
     For $B = 1$ ($\delta = \frac{1}{10 k}$): **$\mathbb{E}[r_T] \ge 0.234 - \frac{1 + 10k + 40 k^2 (T - 2)}{M}$ for ALL $k \ge 1, M \ge 1, T \ge 2$!**
     - At $T = \Theta(D \log M)$: whitened achieves $O(M^{-2}) \to 0$ while myopic 285-bill stays $\ge 0.234 - o(1) = \Omega(1)$ (**unbounded $\Omega(M^2)$ ratio; at $T = c_0 M$, exponential $\Omega(M^{-2} 2^{c_0 M})$ ratio!**).
     - For $p \ge 3$ loud coordinates: two-phase trajectory — fast Phase 1 ($O(p \log M)$ steps) drops $r_t$ to an $M$-independent $\Theta(1)$ plateau ($\approx 0.28$ at $p=3, k=1$), followed by an **$O(1/M^2)$ per-step freeze** ($\Omega(M^2)$ rows to escape!).
   - **Important scope boundary for scalar $c = e_1$ with $B \ge 2$:** With a scalar target and $B \ge 2$ linear combinations, 285-bill is **non-unique** ($B - 1$ spare dimensions have zero immediate bill!), so an agent CAN hide whitened $B=1$ inside slot 2 with **zero immediate 285-bill** and get the full $O(D \log \kappa)$ rate. The stall at $B \ge 2$ holds whenever either (i) the target has rank $B$ (unique drop, proved above), OR (ii) forgetting is raw row-dropping / oblivious Euclidean tie-breaking with $p \ge B$ loud coordinates.
   - **Connection to Item 304:** Even **1-future-row 304 write pricing** ($\arg\min_{w \in U_t} \mathbb{E}_{z'}[\mathrm{err}(\mathrm{span}(w, z'))]$) automatically breaks the $O(1/M)$ stall without installing $\Sigma^{-1}$ by hand (at $D=3, M=1000, T=30$: 285-bill mean `0.521` / med `0.569`, 1-step 304 mean `0.0175` / med `1.35e-3`, whitened exact UB `1.24e-3` / med `4.77e-13`).
   - **Cancellation-free numerical checks (`2000` trials, error computed via $\|w_{2:}\|^2/\|w\|^2$):**
     - $D = 3, M = 1000, T = 50$: 285-bill mean `0.4434` (med `0.4070`) vs whitened exact UB `1.184e-9` (MC med `4.88e-25`).
     - $D = 12, M = 1000, T = 220$: 285-bill mean `0.7878` (med `0.8250`) vs whitened exact UB `7.892e-4` (MC med `3.36e-6`).
     - $D = 3, M = 10000, T = 500$: 285-bill mean `0.4653` vs whitened exact UB `4.07e-143`.

### Lean Status (`FreeForgetChain.lean` & `WriteRuleTrap.lean`)
- `benchmarks/session_theory_v1/neon/regret/FreeForgetChain.lean` (commits `7539bfb8`, `6926d6e1`): compiled cleanly, zero `sorry`, `#print axioms` at EOF (all 7 theorems `[propext, Classical.choice, Quot.sound]`). Accepted by Lead as Lean of Item 297.
- `benchmarks/session_theory_v1/neon/regret/WriteRuleTrap.lean` (commits `4900fef5`, `6926d6e1`): compiled cleanly, zero `sorry`, `#print axioms` at EOF (all 8 theorems `[propext, Classical.choice, Quot.sound]`). Accepted by Lead as Lean of Item 283.

---

## 2026-12-29 — Break of Astra's m227 Claim 4 (`529817aa` & `NOTES_ASTRA.md` §3): OLS Pays $\Theta(s^2 \log T)$ and Symmetric Pooled MLE Pays $\Theta((s^4/S) \log T)$, Not $\Theta(S \log T)$

Audited Astra's five claims in `529817aa` and the full write-up in `NOTES_ASTRA.md` (`d2518c99`):
- **Confirmed exact:** (1) $\mathbb{E}[Y(Y'-MY)] = v - MS$; (2) pooled $v \in \{1,9\}, s^2=1$ gives $M=5/6$, excess $1/15$ per pair, and the static-$\theta$ all-lags-white construction $\sum_{i<t} Y_i / (t-1+1/5)$; (3) sharp ratio $(\sqrt{c}+1)^2/(4\sqrt{c})$ via lower chord of $v/(s^2+v)$ (grid-verified to $2\times 10^{-7}$ at $c = 4, 9, 100$); (4b) static-$\theta$ excess of ignoring shrinkage after first read $\sum \frac{s^4}{2n(s^2+nv)}$; (5) endogenous target $B=\pm 1$, $a=MB$ (exact TD errors vanish for every $M$ while loss is $\frac{1}{2}(M-1)^2$); (§1) quadratic bit obstruction $1 - 2R\ln 2/p^2$ (note minor transpose typo: $(P e_j)_{\text{block 2}} = (A^T)_{:j}/2$); (§2) SGD stability threshold $\eta S < 2/3$ and stationary variance $\eta\tau^2/(2 - 3\eta S)$; (§3) van Trees constants $I_{\mathrm{prior}} = 40$ and $I_{\mathrm{data}} = 130 - 180\ln 2 \approx 5.2335$.
- **BROKEN ON TWO LEVELS (Claim 4 — "Repeated independent pairs teach $K=v/S$ at $\Theta(S \log T)$ excess over a told reader" / `NOTES_ASTRA.md` §3 "$O(S\log(1+T))$"):**
  1. **Even for Astra's own OLS $\hat K_{\mathrm{OLS}} = \mathrm{clip}\!\big(\frac{\sum Y_j Y'_j}{\sum Y_j^2}, [0,1]\big)$, the $\log T$ coefficient is $\Theta(s^2)$, NOT $\Theta(S)$!**
     Astra's exact $n > 2$ regression formula in `NOTES_ASTRA.md` §3 is $\frac{\tau^2}{2(n-2)}$ with $\tau^2 = S(1 - K^2) = s^2(1 + K) \in [s^2, 2 s^2]$ — the $S$ cancels identically! Bounding $\tau^2 \le S$ throws away the factor $S/s^2 = 1 + v/s^2$. Early-turn excess is only an additive constant in $T$: $O(S)$ at $n=0$, $\Theta(\sqrt{S s^2})$ at $n=1$ (Cauchy tail clipped at 1), $O(s^2 \ln(S/s^2))$ at $n=2$. Total projected-OLS cumulative excess is $O(S) + \Theta(s^2 \log T)$ (in fact $\sim \frac{s^2(1+K)}{4}\ln T$ as $K \to 1$, since clipping at $1$ removes the upper half of the error). Astra's van Trees lower bound fixed $S=1$ with $\mathbb{E}[s^2] = 1/2$, masking the $s^2/S$ separation.
  2. **Stronger solution breaking OLS itself by ANOTHER factor of $1/(1-K^2) \approx S/(2 s^2)$ (quadratic $(S/s^2)^2$ gain over $\Theta(S \log T)$!):**
     In Astra's model ($Y, Y' = \theta + \text{iid }\mathcal{N}(0, s^2)$), $Y$ and $Y'$ have **equal marginal variance** $S$. Regressing $Y'$ on $Y$ discards the equal-variance information in $\sum Y_j'^2$. Using the **symmetric pooled MLE**
     $$\hat K_{\mathrm{pool}} = \mathrm{clip}\!\left(\frac{2\sum_{j=1}^n Y_j Y'_j}{\sum_{j=1}^n (Y_j^2 + Y_j'^2)},\; [0,1]\right) = \mathrm{clip}\!\left(\frac{1 - R_n}{1 + R_n},\; [0,1]\right), \qquad R_n = \frac{1-K}{1+K} F_{n,n}$$
     (still 2 scalar sufficient statistics, no knowledge of $v$ or $s^2$, and naturally bounded in $[-1, 1]$ so finite risk even unclipped at $n = 1$!):
     - The $2\times 2$ Fisher information for $(S, K)$ from one pair $(u, w) = ((Y+Y')/\sqrt{2}, (Y-Y')/\sqrt{2})$ has $I_{SS} = 1/S^2$, $I_{SK} = -K/(S(1-K^2))$, $I_{KK} = (1+K^2)/(1-K^2)^2$.
     - Eliminating unknown nuisance $S$ gives exact efficient Fisher information $I_{K \mid S} = I_{KK} - I_{SK}^2/I_{SS} = \frac{1}{(1-K^2)^2}$, so the unknown-$S$ Cramér-Rao floor on per-step excess is $\frac{S}{2 n I_{K \mid S}} = \frac{S(1-K^2)^2}{2 n} = \frac{s^4(1+K)^2}{2 S n}$.
     - $\hat K_{\mathrm{pool}}$ achieves this **exact** Cramér-Rao floor asymptotically ($\mathrm{Var}(\hat K_{\mathrm{pool}}) = \frac{(1-K^2)^2}{n}(1 + O(1/n))$), giving cumulative excess
       $$O(S)\big|_{n=0} + \underbrace{0.353\sqrt{S s^2}}_{n=1} + O(s^2)\big|_{n=2} + \frac{s^4(1+K)^2}{2 S}\ln T = O(S) + \Theta\!\left(\frac{s^4}{S}\log T\right)$$
       (strictly beating OLS for every $v > 0$, by factor $\frac{1}{1-K^2} \approx \frac{S}{2 s^2}$ in the $\log T$ coefficient, and beating $\Theta(S \log T)$ by $\Theta((S/s^2)^2)$!).
     - Even in the **asymmetric** vector setting where $\mathrm{Var}(Y') = S' \ne S$ (so OLS is tight), the $\log T$ rate is $\frac{\tau^2}{2}\ln T = \frac{S' - K^2 S}{2}\ln T$, still not $\Theta(S \log T)$.
  - *Numerical check ($s^2 = 1, T = 500$, 20k–50k reps):* at $v = 1000$ ($S = 1001$, $K = 0.999$), tail `n=5..499` excess: unnormalized moment estimator **`4,715.7`** (analytic `4,707.5`), `OLS_proj` **`2.702`** (unclipped pred `5.284`, clipped halves to `~2.64`), `Pool_proj` **`0.0186`** (analytic `n=100..499` ratio `1.042` converging to `1.000`). Full `n=1..499` sum: `Pool_proj = 11.70` (`11.05` from $n=1$ alone, scaling as `0.352 sqrt(S s^2)` verified up to $v = 10^4$), `OLS_proj = 18.64`, vs $S\ln T \approx 6,220$.

