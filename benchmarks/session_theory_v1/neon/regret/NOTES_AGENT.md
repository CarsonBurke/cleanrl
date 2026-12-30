# Acting and the Whole Agent (`NOTES_AGENT.md`)

## 1. Audit of REGRET_LINE 331 and 332 (`audit_331_332_v1.py`, mlq job 51015)

### Pre-registered Rival Predictions & Honest Scoring
1. **331 critic (`moving_weights_critic_v1.py`) — unvisited-state discrepancy:** Line 17 averages squared error unweighted over all 6 states rather than visited states (`docstring`).
   - *Prediction 1a:* Evaluating on visited states $s_t$ shrinks the `plain` vs `told` gap at $\eta = 0.01$ by $\ge 30\%$.
   - *Result:* **FAILED.** `told` retains the same advantage on visited states (`eta=0.001`: `plain .1277` vs `told .0463` vs `exactG .0299`; `eta=0.01`: `.2078` vs `.1243` vs `.0875`; `eta=0.1`: `.1990` vs `.1748` vs `.0801`). The critic table in 331 stands.
2. **331 pay (`moving_weights_pay_v1.py`) — same-turn quadratic $d^2$ bug:** Line 21 updates `G[s, s, :]` with `K * d * sc`, then line 23 shifts `V += (E * d) * (G @ sc)`, injecting $+\eta k \, d^2 \|\text{sc}\|^2 > 0$ on every turn.
   - *Prediction 1b:* Shifting with pre-update `G` (`told_causal`) eliminates the $V$ blowup and erases the `-.006` loss; even fixed `told` and `exactG` gain $< +0.01$ over `plain`.
   - *Result:* **PARTIALLY HELD / PARTIALLY BEATEN.** Bug confirmed dramatically: `told_buggy` had `mean(V - Vt) @ eta=1 = +2,422,337.45`, dropping to `-3.28` under `told_causal`, which ties `plain` (`.8125/.8939` vs `.8128/.8914` at 500/2000). **Beaten on `exactG`:** `exactG` reached `.8331/.9049` (`+0.0203` at 500, `+0.0135` at 2000), recovering ~40% of `true_every1`'s gain (`.8648/.9249`), though still showing `+3.08` second-order tangent overshoot at $\eta = 1$.
3. **332 (`early_loss_v1.py`) — zero-ridge shrinkage break & premature extinction of tried acts:**
   - Lead's `pool` solved $(c_i + k) Q_i - g \sum_{s'} H_{i, s'} V(s') = Y_i$, shrinking $Q(s,a)$ toward **0** while true $V \approx 8\text{–}9.5$, imposing $-\frac{k}{c_i+k} g \bar{V}$ bias against rare/untried acts and doubling untried optimal-act errors at $t=100$ (`.20` vs `.11`).
   - *Prediction 2a (neutral-prior pooling):* Shrinking $\hat{R} = Y/(c+k)$ to 0 and $\hat{P} = (H + k/S)/(c+k)$ to uniform $1/S$ eliminates the 100-turn deficit and beats `all`/`taken` at 100/500/2000 ($\ge .72 / .85 / .915$).
   - *Result:* **MAIN CLAIM BROKEN (100-turn threshold missed).** `pool_neutral` hits **`.651 / .846 / .915`** (vs `pool_zero` `.602/.807/.895`, `all` `.652/.815/.893`), wiping out the `-.050` deficit at 100 and closing 42% (500) and 49% (2000) of the gap from `all` to `seen1T` (`.889/.938`).
   - *Predictions 2b & 2c (why tried acts stay misjudged):* **HELD.**
     - In `all` at $t=500$, **91%** of tried-wrong optimal actions ($0.10/0.11$) are extinct ($p < 1\%$) with median count **2.0** (at $t=2000$: 78% extinct, median count **6.0**). Because `th += eta * (Q - V)` omits the $p(a|s)$ factor, one unlucky landing or zero-init lag causes every subsequent visit to state $s$ to push $\theta(s, a^*)$ down without sampling $a^*$, freezing $c(s, a^*)$ permanently.
     - `pool_trueR` (`.656/.851/.920`) stays near `pool_neutral` (rewards are noiseless after 1 try), while `pool_trueP` (`.704/.863/.928`, **0.00% extinct** at 500 & 2000) closes nearly the entire honest gap. Furthermore, `seen1T` (`.684/.889/.938`) leaks true $(R, P)$ of *untried* actions at next states $s'$ inside $V^\pi(s')$.

---

## 2. Single Noise-Free Objective for Acting, Keeping, and Reading Under Moving Weights

All theorems in this section are machine-checked in [`SingleObjectiveSaddle.lean`](SingleObjectiveSaddle.lean) (zero `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]`).

### 2.1 Why a Single-Extremum Objective Is Impossible (`joint_scalar_max_nogo`, `bregman_pay_distortion`)
Consider any per-turn scalar score $\ell(g, v)$ (outcome $g$, critic read $v$) jointly maximized (or minimized) over acting, keeping, and multi-state reading:
- If $\ell$ strictly calibrates reading on sure outcomes ($v \neq g \implies \ell(g, v) < \ell(g, g)$), and orders deterministic-pay state transitions by expected pay ($\frac{1}{2}(F(m+\sigma)+F(m-\sigma)) = F(m)$ for $F(g) := \ell(g, g)$), then for every $\sigma \neq 0$ at the calibrated read $v = m$:
  $$\frac{1}{2}\big(\ell(m+\sigma, m) + \ell(m-\sigma, m)\big) < \ell(m, m).$$
- For any quadratic Bregman score: joint maximization of $c g - \frac{\alpha}{2}(g - v)^2$ ($c, \alpha > 0$) is strictly risk-averse (a better uncertain act $\varepsilon \pm \sigma$ with $0 < \varepsilon < \frac{\alpha}{2c}\sigma^2$ loses to a sure $0$), and joint minimization of cost $-c g + \frac{\alpha}{2}(g - v)^2$ is also strictly risk-averse (`joint_scalar_min_nogo`); conversely the naive saddle $\max_{\text{act}}\min_v [c g + \frac{\alpha}{2}(g - v)^2]$ is strictly risk-seeking (`-ε ± σ` beats `0`, `bregman_pay_distortion`). (Sign prose corrected after Astra's review.)
- **Consequence:** This holds even on deterministic bodies with *epistemic* uncertainty over unknown $\omega$. Therefore **saddle duality ($\min_V \max_{\pi, F, \alpha}$)** is the minimal exact single-objective structure that calibrates multi-state reading without distorting risk-neutral acting or keeping.

### 2.2 The Objective (Two Lines) and Its Exact Lived-Row Slopes
Work on the **augmented state** $z_t = (x_t, w_t)$ (observation + carried weights/belief), where $w_t$ moves every turn via a feasible write $w_{t+1} = F(u_t)$ from pre-write $u_t = (w_t, x_t, a_t, r_t, x_{t+1})$, and a joint decision $u = (a, F_t)$ chooses both act and write. Let $V$ be anchored at end-of-life ($V_0 \equiv 0$, indexing turns remaining $0 \dots T$), let $\delta_i(V) := r_i + V_i(x_i, w_i) - V_{i+1}(x_{i+1}, w_{i+1})$ be the lived augmented-state Bellman error, and let $\alpha_i(x_{i+1}, w_{i+1}) \ge 0$ be a **predictable** dual multiplier (chosen before the transition $(r_i, x_i)$ is realized):

$$\boxed{\mathcal{L}(V;\, \pi, F, \alpha) \;=\; V_T(z_0) \;+\; \sum_{i=0}^{T-1} E_{\pi, F}\!\left[\, \alpha_i(z_{i+1})\,\delta_i(V) - \frac{1}{2}\big(\alpha_i(z_{i+1}) - 1\big)^2 \,\right], \qquad \alpha_i \ge 0,\; V_0 \equiv 0.}$$

$$\min_{V:\, V_0=0}\;\max_{\pi, F,\; \alpha \ge 0}\;\mathcal{L}(V;\, \pi, F, \alpha).$$

**Exact properties proved in `SingleObjectiveSaddle.lean`:**
1. **Zero double-sampling bias (`zero_double_sampling_bias`, `saddleTerm_alphaStar`):** Because $\alpha_i(z_{i+1})$ is predictable, $E[\alpha_i \delta_i - \frac{1}{2}(\alpha_i - 1)^2 \mid z_{i+1}] = \alpha_i \bar\delta_i - \frac{1}{2}(\alpha_i - 1)^2$, maximized at $\alpha_i^* = \max(0, 1 + \bar\delta_i)$ with value $\bar\delta_i + h(\bar\delta_i)$, where $h(d) = \frac{1}{2} d^2$ ($d \ge -1$) and $-d - \frac{1}{2}$ ($d < -1$) satisfies $h(d) \ge 0$, $h(d) = 0 \iff d = 0$, and $d \le 0 \implies d + h(d) \le 0$.
2. **Exact risk-neutral life pay at $\alpha \equiv 1$ (`telescoping_at_one`):** $\mathcal{L}(V; \pi, F, 1) = J(\pi, F)$ identically for every anchored $V$, with zero variance distortion.
3. **Strong duality — zero saddle gap (`strong_duality_saddle`):**
   $$\min_{V:\, V_0=0}\max_{\pi, F, \alpha \ge 0} \mathcal{L} \;=\; \max_{\pi, F}\min_{V:\, V_0=0}\max_{\alpha \ge 0} \mathcal{L} \;=\; V^{\mathcal{W}*}_T(z_0),$$
   attained at $(V^{\mathcal{W}*}, \pi^*, F^*, \alpha \equiv 1)$. Acting, keeping (within $\mathcal{W}$), and reading are simultaneously optimal.
4. **Exact lived-row slopes (noise-free — no REINFORCE / no action luck needed):**
   - **Dual $\alpha$ (ascent, projected $\ge 0$):** single-row unbiased slope $\delta_i - (\alpha_i - 1)$.
   - **Reading $V$ (descent, `lived_slope_V_cancellation`):** the $1$ part of $\alpha_i = 1 + (\alpha_i - 1)$ cancels $\nabla V_T(z_0)$ identically pathwise, leaving purely:
     $$\nabla_V \mathcal{L} \;=\; \sum_{i=0}^{T-1} E_{\pi, F}\Big[ (\alpha_i - 1)\big(\nabla_V V_i(x_i, w_i) - \nabla_V V_{i+1}(x_{i+1}, w_{i+1})\big) \Big].$$
     (On a deterministic body, $\alpha_i - 1 = \delta_i$ on one row with zero double-sampling bias; on a stochastic body, predictable $\alpha_i$ removes double-sampling bias.)
   - **Acting $a_i$ and Keeping $w_i$ (ascent, deterministic):** at $\alpha = 1$, $\mathcal{L} = J(\pi, F)$ directly; locally from the Bellman optimality of $(V^*, \pi^*, F^*)$, acting maximizes $Q(x, w, a) = E[r + V(x', w') \mid x, w, a]$ (which includes the **lived write gain** $V(x', w') - V(x', w)$!) and keeping maximizes $V(x', w')$ over feasible $w' \in \mathcal{W}(u)$ (a gradient on **what is kept $w'$**, not through a recurrence, avoiding 324's trap).

### 2.3 Exact Loss Against 304's Bill (`saddle_loss_bound_and_subsolution`, `bridge_to_304_bill`)
For any full-memory Bayes model $B$ (`ControlledForgetting.Body`), any executed course $C$ of a moving-weight learner $(\pi, F)$ in memory class $\mathcal{W}$, any realizable `B`-course $C_{\text{opt}}$ from the same start implementing $M$'s optimum $V^{\mathcal{W}*}$ (so $0 \le V^*_{\text{full}} - V^{\mathcal{W}*}$, certified in Lean; corrected after Astra's review), and any anchored critic $V$ ($V_0 \equiv 0$):
$$\underbrace{\sum_{i < T} \text{actionGap}_i + \sum_{i < T} \text{writeGap}_i}_{\text{exact 304 bill } V^*_{\text{full}} - J(\pi, F)} \;\le\; \underbrace{\big(V^*_{\text{full}} - V^{\mathcal{W}*}\big)}_{\text{memory-class floor}} \;+\; \underbrace{\big(\max_{\alpha \ge 0}\mathcal{L}(V; \pi^*, F^*, \alpha) - V_T(z_0)\big)}_{\text{rival saddle excess (}\le 0\text{ if } V \ge \mathcal{T}_{\mathcal{W}} V\text{)}} \;+\; \underbrace{\Big(-\sum_{i < T} E_{\pi, F}[\bar\delta_i(V)]\Big)}_{\text{own lived Bellman residual}}.$$
And if $V$ is an **anchored joint act+write sub-solution** ($V_0 = 0$ and $\bar\delta_i(V; \pi, F) \ge 0$ on-path), then $V_T(z_0) \le J(\pi, F)$ with **zero procrastination** for both acting and keeping.

### 2.4 Honest Epistemic Boundary (`self_excusing_forgetting_witness`)
On the 2-step hidden-bit body (305/316), a forgetful writer with $V \equiv 0, \alpha \equiv 1$ satisfies $\bar\delta_i = 0$ everywhere on-path, $\mathcal{L}(0; \pi_{\text{wipe}}, 1) = 0 = J(\pi_{\text{wipe}})$, and zero local write slope $V(1, \text{kept}) - V(1, \text{wiped}) = 0$, yet loses 304 write gap $= 1$. **On-path saddle stationarity alone cannot rescue a self-excusing bad write**; escaping it requires either sufficient-statistic writes (319/325) or off-path belief generalization of $V(x, w)$.

---

## 3. Comparison with 333 (Astra's `BoundedStore`) and Answers to Lead's Two Questions

### 3.1 Does $\mathcal{L}$ reduce to 333 on 333's body?
**No — and the exact structural reason is 328 under control:**
- In 333 ($r_t = g \cdot a_t - \frac{1}{2} a_t^2 + H_t - H_{t+1}$, unobserved store $H_t$ of range $B$), the hidden store breaks Markov sufficiency of $(x_t, w_t)$.
- In our saddle objective $\mathcal{L}$, restricting $\alpha_i \equiv \alpha_0$ (a single constant multiplier over prefixes) telescopes $\sum \delta_i = \sum r_i - V_T(z_0)$ and cancels $H_0 - H_T$ just like 333. Letting $\alpha_i(z)$ vary per augmented state enforces 1-step Bellman consistency $\bar\delta_i = 0$, which fails when an unmodeled hidden store $H_t$ creates nonzero conditional discrepancy $E[H_t - H_{t+1} \mid z]$.
- **Where $\mathcal{L}$ is strictly stronger than 333:**
  1. *Stochastic transitions (`totals_chance_v1.py`, Astra's Brownian limit):* 333's prefix regression $P_t / A_t$ suffers permanent $O(1)$ error ($\sqrt{1-c^2}\int W V / \int W^2$) and never settles, whereas 1-step Bellman $V(x, w)$ in $\mathcal{L}$ settles at $O(1/\sqrt{T})$.
  2. *Controlled states and unknown non-quadratic pay:* 333 requires known $-\frac{1}{2}a^2$ and flow $a \in [1, 2]$ bounded away from $0$; $\mathcal{L}$ needs no known action cost and handles arbitrary state transitions $P(x' \mid x, a)$.
  3. *Value of moving weights (332's extinction problem):* 333 admits zero-flow traps if $a = 0$ is allowed; $\mathcal{L}$ values the write gain $V(x', w') - V(x', w)$ directly inside $Q(x, w, a)$.
- **Summary:** 333 and $\mathcal{L}$ are the two endpoints of 328 under control (telescoping prefix totals vs 1-step augmented-state Bellman). When $(x, w)$ is sufficient (fully observed controlled MDP, e.g., 332 tables or HalfCheetah), $\mathcal{L}$ applies directly; when an unmodeled hidden store exists, $\mathcal{L}$ needs the store inside $w_t$ (or a prefix-level test as in 328).

### 3.2 Where does neutral pooling's $k$ come from — or can it be avoided?
**An initial belief $w_0$ at turn 0 cannot be avoided** (Bayes-optimality itself is relative to a prior; before any $(s, a)$ is visited twice, lived rows carry zero information about noise variance $\sigma_R^2$ or transition concentration $\alpha_0$).
**What CAN be avoided is freezing $k$ as a hand-set dial:**
- $k_R = \sigma_R^2 / \tau_R^2$ (reward noise-to-signal ratio) and $k_P = \alpha_0$ (Dirichlet transition concentration) are **empirical-Bayes hyperparameters** identifiable online from lived repeat counts via marginal likelihood (MacKay/REML for $k_R$ as in `honest_tau_saved.py`; Dirichlet-Multinomial Polya marginal likelihood for $k_P$ from observed repeat-landing rates). On 332's tables ($\sigma_R^2 = 0$, $P \sim \text{Dir}(0.3)$), empirical Bayes drives $k_R \to 0^+$ after the first revisited $(s, a)$ and infers $\alpha_0 \approx 1.8$ without hand-setting $k$. Only the turn-0 hyperprior cannot be avoided.

### 3.3 How does the mend for premature act extinction come out of the ONE objective?
In 332, good acts died after 1 unlucky landing for two reasons, both eliminated by $\mathcal{L}$ with no probability floor, no UCB bonus, and no added noise:
1. **No drifting logit table $\theta$ with fixed step $\eta$:** `th += eta * (Q - V)` kept subtracting from $a^*$ on every visit to $s$ even with zero new evidence on $a^*$. Under $\mathcal{L}$, acting reads directly off $a_t \in \arg\max_a Q(x_t, w_t, a)$ (or precision-scaled belief update), so one unlucky draw never triggers an irreversible exponential death spiral.
2. **Moving-weight target $r_t + V(x_{t+1}, w_{t+1})$ instead of frozen $r_t + V(x_{t+1}, w_t)$:** $Q(x, w, a)$ predicts $r_t + V(x_{t+1}, w_{t+1}) = [r_t + V(x_{t+1}, w_t)] + [V(x_{t+1}, w_{t+1}) - V(x_{t+1}, w_t)]$. For a high-count act ($w_{t+1} \approx w_t$), the write gain vanishes; for an untried or once-tried act (high belief leverage $v_t(x, a)$), $w_t \to w_{t+1}$ moves $V$ substantially, so a critic that takes $(x, w, a)$ (including its own belief leverage $v_t(x, a)$) learns the write gain directly from earlier lived rows where high-leverage acts raised $V$.

---

## 4. Proposal: The Smallest Honest Agent (On Paper — Before Any Run)

### What it carries (one state $w_t$ — everything retained between turns)
1. **Evidence / belief summary $(\Lambda_t, b_t, \hat\sigma_t^2)$** over features $\phi(x, a)$ (**DERIVED** from 319 & 325):
   - In small tables: per-$(s, a)$ counts $c$, reward totals $Y$, transition counts $H$, and online empirical-Bayes scales $(\hat{k}_R, \hat{k}_P)$ + neutral running mean $\bar{r}_t$.
   - In continuous bodies (future HalfCheetah): low-rank precision sketch $\Lambda_t$ ($r \cdot d$, 325) + linear/neural weights + MacKay effective-df innovation scale $\hat\tau_t^2$.
   - Gives both the current neutral-prior belief read $\hat\mu_t(x, a)$ and its leverage/doubt $v_t(x, a) = \phi^\top \Lambda_t^{-1} \phi$ with **no learning rate**.
2. **Augmented-state critic & predictable dual $(V_\chi(x, w), Q_\chi(x, w, a), \alpha_\xi(x, w))$** (**DERIVED** structure, **GUESSED** parameterization):
   - Takes $(x, a)$ together with the belief's own summary of that query $(\hat\mu_t(x, a), v_t(x, a))$ and horizon/rate structure ($V_0 \equiv 0$, anchored; or rate+savings $L\rho(w) + h(x, w) + G_L(x, w)$ from Items 1–3).

### The one objective
$$\min_{V, Q:\, V_0=0}\;\max_{\pi, F,\; \alpha \ge 0}\; \mathcal{L}(V;\, \pi, F, \alpha) \;=\; V_T(z_0) + \sum_{i < T} E_{\pi, F}\!\left[\alpha_i(z_{i+1})\,\delta_i(V) - \frac{1}{2}(\alpha_i(z_{i+1}) - 1)^2\right].$$

### The write and act every turn (noise-free)
1. **Act (deterministic):** $a_t \in \arg\max_a Q(x_t, w_t, a)$.
2. **Observe $(r_t, x_{t+1})$, write evidence (no learning rate):** update $(\Lambda_t, b_t, \hat\sigma_t^2) \to (\Lambda_{t+1}, b_{t+1}, \hat\sigma_{t+1}^2)$ by exact incremental Bayes / Sherman-Morrison (319); when memory is tight ($r < M$), compress $u_t \to w_{t+1} \in \mathcal{W}(u_t)$ along $\nabla_{w'} V(x_{t+1}, w')$ (not through a recurrence).
3. **Update reading & dual $(V, Q, \alpha)$ on the lived transition $(x_t, w_t, a_t, r_t, x_{t+1}, w_{t+1})$:**
   - Compute lived augmented-state error $\delta_t = r_t + V(x_{t+1}, w_{t+1}) - Q(x_t, w_t, a_t)$ (with $V(x_{t+1}, w_{t+1}) = \max_{a'} Q(x_{t+1}, w_{t+1}, a')$).
   - Step $\alpha(x_t, w_t, a_t)$ up along $\delta_t - (\alpha_t - 1)$ (projected $\ge 0$); step $(V, Q)$ down along $(\alpha_t - 1)(\nabla V(x_{t+1}, w_{t+1}) - \nabla Q(x_t, w_t, a_t))$, scaled by curvature/precision (no fixed learning rate in linear heads).

### Explicit Separation: Derived vs Guesses (Attack Surfaces for Lead & Peer!)
- **DERIVED (proved in Lean):**
  1. Saddle duality is necessary (`joint_scalar_max_nogo`, `bregman_pay_distortion`).
  2. $\mathcal{L}$ has strong duality $= V^{\mathcal{W}*}$, zero double-sampling bias, exact risk-neutral life pay at $\alpha = 1$, exact lived-row $V$-slope cancellation, exact loss bound against 304 (`bridge_to_304_bill`), and zero procrastination for anchored sub-solutions (`SingleObjectiveSaddle.lean`).
  3. Optimal linear-Gaussian evidence update is Kalman/Sherman-Morrison with no learning rate (319); on-path saddle residual alone cannot escape self-excusing bad writes (`self_excusing_forgetting_witness`).
- **GUESSES (unproved — prime targets for attack!):**
  1. *Cold-start / early belief generalization:* Before seeing enough high-leverage lived rows where $\Delta V^{\text{write}} > 0$, a deterministic greedy actor $a_t = \arg\max_a Q(x_t, w_t, a)$ could lock onto a safe suboptimal act if $Q$ is initialized flat/pessimistic or its first high-leverage try lands badly (Item 21, `TwoLooks.lean`). Does the write-gain signal $V(x', w') - V(x', w)$ wake up early enough on 332's tables without any installed optimism?
  2. *Online saddle stability:* Simultaneous updates of $(V, Q, \alpha)$ on a single nonstationary life can oscillate or lag; whether curvature-scaled steps on $(V, Q, \alpha)$ converge faster than `pool_neutral` in 100–500 turns is untested.
  3. *Unknown horizon / no discount:* In a continuing life (like 332's 2000 turns or HalfCheetah) without a fixed terminal step $T$, turning the anchored finite-horizon form $V_0 \equiv 0$ into a horizon-free rate+savings form $L \rho(w) + h(x, w) + G_L(x, w)$ without installing a discount $\gamma$ or horizon $L$ is still a guess.
  4. *Small-memory compression ($r < M$) and hidden stores:* When $w_t$ cannot hold full $(\Lambda_t, b_t)$ or an unobserved store $H_t$ exists (333), $\nabla_{w'} V$ relies on off-path generalization of $V(x, w)$ (Theorem 4's boundary) and does not yet bridge to 333's prefix-telescoping protection.
