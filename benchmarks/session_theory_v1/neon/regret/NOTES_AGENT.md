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
- **Consequence:** This rules out any **pointwise per-turn single-score** extremization $\sum_t \ell(g_t, v_t)$ over `(act, read)` (it does not prove saddle duality is necessary among *all* possible non-additive or non-extremum objectives; narrowed after Astra's review).

### 2.2 The Objective (Two Lines), Kin, Units, and Exact Lived-Row Slopes
Work on the **augmented state** $z_t = (x_t, w_t)$ (observation + carried weights/belief), where $w_t$ moves every turn via a feasible write $w_{t+1} = F(u_t)$ from pre-write $u_t = (w_t, x_t, a_t, r_t, x_{t+1})$, and a joint decision $u = (a, F_t)$ chooses both act and write. Let $V$ be anchored at end-of-life ($V_0 \equiv 0$, indexing turns remaining $0 \dots T$), let $\delta_i(V) := r_i + V_i(x_i, w_i) - V_{i+1}(x_{i+1}, w_{i+1})$ be the lived augmented-state Bellman error, and let $\alpha_i(x_{i+1}, w_{i+1}) \ge 0$ be a **predictable** dual multiplier (chosen before the transition $(r_i, x_i)$ is realized):

$$\boxed{\mathcal{L}_\beta(V;\, \pi, F, \alpha) \;=\; V_T(z_0) \;+\; \sum_{i=0}^{T-1} E_{\pi, F}\!\left[\, \alpha_i(z_{i+1})\,\delta_i(V) - \frac{\beta}{2}\big(\alpha_i(z_{i+1}) - 1\big)^2 \,\right], \qquad \alpha_i \ge 0,\; V_0 \equiv 0.}$$

$$\min_{V:\, V_0=0}\;\max_{\pi, F,\; \alpha \ge 0}\;\mathcal{L}_\beta(V;\, \pi, F, \alpha).$$

*Kin and units (conceded after Lead's review):*
- Eliminating $\alpha \ge 0$ yields life pay plus a Huberized squared conditional Bellman error $\sum E[h_\beta(\bar\delta_i)]$: this is the known primal-dual Bellman form (**Dai et al. 2018, SBEED**; applied here to moving-weight augmented states $(x, w)$).
- **Units of $\beta$:** The factor $\beta$ (set to $1$ in `SingleObjectiveSaddle.lean`) **has units of pay**! Multiplying all pay by $10$ shifts the cutoff $\bar\delta_i = -\beta$ and rescales the quadratic against pay unless $\beta$ itself scales with pay (e.g., an empirical reward scale $\hat\tau$ from MacKay/REML). Setting **$\beta = 0$** (the pure Bellman LP) is completely unit-free, at two exact costs: (i) loss of smoothness ($\max_{\alpha \ge 0} \alpha \bar\delta \in \{0, +\infty\}$ has no finite gradient in $\alpha$), and (ii) loss of on-path $V$-uniqueness for suboptimal policies (any super-solution $V \ge V^*$ gives $0$ penalty when $\beta = 0$, whereas $\beta > 0$ pins $V = V^*$ on-path via $h_\beta(\bar\delta) > 0$).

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
- **Acting $a_i$ (ascent, deterministic):** locally from Bellman optimality, acting maximizes $Q(x, w, a) = E[r + V(x', w') \mid x, w, a]$ (which includes the **lived write gain** $V(x', w') - V(x', w)$). Note on greedy ties (Astra's catch): exact derivative telescoping of $r_t + V(x_{t+1}, w_{t+1}) - Q(x_t, w_t, a_t)$ requires evaluating $V$ along the executed action $Q(x_{t+1}, w_{t+1}, a_{t+1})$, not an arbitrary subgradient of $\max_a Q$ at ties.
- **Keeping / Writing $w'$ (BROKEN as `argmax V(x', w')` — Astra's wishful-thinking break, proved in [`WriteBregman.lean`](WriteBregman.lean)):**
  - *Break:* Even with exact Bayes $V^*$ everywhere on honest states, maximizing $V^*(x', w')$ over $w'$ varies the physical conditional law *together* with $w'$ (self-delusion). On $B = \pm 1$, pay $aB - a^2/2$, honest mean $b$: $V^*(w) = w^2/2$, true fixed-law payoff $J(b, w) = bw - w^2/2$. At $w = b$, $\partial_w J = 0$ while $\partial_w V^* = b$; at $b = 1/4$ with codes $\{0, 1\}$, $V^*$ picks $1$ (earning $-1/4$) while $J$ picks $0$ (earning $0$).
  - *Exact fixed-law pullback (`WriteBregman.bregman_write_gap_general`):* In belief coordinates $b$ where $J(b, w)$ is affine in $b$, $J(b, w) = V^*(w) + \langle q(\pi_w), b - w \rangle = V^*(b) - D_{V^*}(b \| w)$, so 304's write gap is the **Bregman divergence of $V^*$**. In arbitrary nonlinear weight coordinates, forcing a write still requires Astra's two-argument $J(u, w)$ or belief-linear structure. Combined with 326 / `self_excusing_forgetting_witness`, the on-path saddle does **not** choose what to keep in small memory; that remains Astra's part.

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
  1. *Stochastic transitions (`totals_chance_v1.py`, Astra's Brownian limit):* 333's prefix regression $P_t / A_t$ suffers permanent $O(1)$ error ($\sqrt{1-c^2}\int W V / \int W^2$) and never settles, whereas a fixed-policy 1-step Bellman fit (`own h`) settles at $O(1/\sqrt{T})$ (note: finite-sample convergence of online saddle optimization under moving weights is not proved by population saddle duality alone; narrowed after Astra's review).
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
2. **Observe $(r_t, x_{t+1})$, write evidence (no learning rate):** update $(\Lambda_t, b_t, \hat\sigma_t^2) \to (\Lambda_{t+1}, b_{t+1}, \hat\sigma_{t+1}^2)$ by exact incremental Bayes / Sherman-Morrison (319); small-memory compression ($r < M$) is NOT solved by $\nabla_{w'} V$ (broken by Astra's wishful-thinking counterexample, `WriteBregman.lean` — requires fixed-law $J(u, w')$ or value-Bregman projection $D_{V^*}(b \| w)$ in belief-linear coordinates, and remains Astra's part).
3. **Update reading & dual $(V, Q, \alpha)$ on the lived transition $(x_t, w_t, a_t, r_t, x_{t+1}, w_{t+1})$:**
   - Compute lived augmented-state error $\delta_t = r_t + Q(x_{t+1}, w_{t+1}, a_{t+1}) - Q(x_t, w_t, a_t)$ along the executed action $a_{t+1}$ (so derivatives telescope cleanly even at greedy ties; corrected after Astra's review).
   - Step $\alpha(x_t, w_t, a_t)$ up along $\delta_t - \beta(\alpha_t - 1)$ (projected $\ge 0$); step $Q$ down along $(\alpha_t - 1)(\nabla Q(x_{t+1}, w_{t+1}, a_{t+1}) - \nabla Q(x_t, w_t, a_t))$, scaled by curvature/precision.

### Explicit Separation: Derived vs Guesses (Attack Surfaces for Lead & Peer!)
- **DERIVED (proved in Lean):**
  1. Pointwise per-turn single-score extremization over `(act, read)` is strictly risk-averse; naive Bregman `max_act min_v` is strictly risk-seeking (`joint_scalar_max_nogo`, `joint_scalar_min_nogo`, `bregman_pay_distortion`).
  2. $\mathcal{L}$ (kin: Dai et al. 2018 SBEED, here on moving-weight states) has strong duality $= V^{\mathcal{W}*}$, zero double-sampling bias, exact risk-neutral life pay at $\alpha = 1$, exact lived-row $V$-slope cancellation, exact loss bound against 304 (`bridge_to_304_bill`, with realizable `C_opt`), and zero procrastination for anchored sub-solutions (`SingleObjectiveSaddle.lean`).
  3. Optimal linear-Gaussian evidence update is Kalman/Sherman-Morrison with no learning rate (319); on-path saddle residual alone cannot escape self-excusing bad writes (`self_excusing_forgetting_witness`), and naive `argmax_{w'} V*(w')` fails via wishful thinking (`WriteBregman.lean`).
- **GUESSES (unproved — prime targets for attack!):**
  1. *Cold-start / early belief generalization:* Before seeing enough high-leverage lived rows where $\Delta V^{\text{write}} > 0$, a deterministic greedy actor $a_t = \arg\max_a Q(x_t, w_t, a)$ could lock onto a safe suboptimal act if $Q$ is initialized flat/pessimistic or its first high-leverage try lands badly (Item 21, `TwoLooks.lean`). Does the write-gain signal $V(x', w') - V(x', w)$ wake up early enough on 332's tables without any installed optimism?
  2. *Online saddle stability:* Simultaneous updates of $(V, Q, \alpha)$ on a single nonstationary life can oscillate or lag; whether curvature-scaled steps on $(V, Q, \alpha)$ converge faster than `pool_neutral` in 100–500 turns is untested.
  3. *Unknown horizon / no discount:* In a continuing life (like 332's 2000 turns or HalfCheetah) without a fixed terminal step $T$, turning the anchored finite-horizon form $V_0 \equiv 0$ into a horizon-free rate+savings form $L \rho(w) + h(x, w) + G_L(x, w)$ without installing a discount $\gamma$ or horizon $L$ is still a guess.
---

## 5. Testing the Live Idea (Lead's Point 4): Critic $Q(x; \mu, v)$ Pooling Learning Worth Across Situations

### 5.1 Paper Analysis (Before Running `doubt_critic_v1.py`)
Represent $Q(s, a; w_t) = \hat Q^{\text{pool}}_t(s, a) + \beta_t \cdot d_t(s, a)$, where $\hat Q^{\text{pool}}_t$ is the neutral-prior pooled frozen-belief worth from $w_t$, $d_t(s, a)$ is the belief doubt ($1/\sqrt{c_t(s,a)+k}$ or plug-in posterior std), and $\beta_t$ starts at **$\beta_0 = 0$** (no optimism, no bonus, no closed-form VoI, no sign clip $\beta \ge 0$).

On each lived transition $(s_t, w_t, a_t, r_t, s_{t+1}, w_{t+1})$, the moving-weight residual of $\hat Q^{\text{pool}}_t$ is:
$$\Delta_t := r_t + g \hat V^{\text{pool}}_{t+1}(s_{t+1}) - \hat Q^{\text{pool}}_t(s_t, a_t) = \underbrace{\big(r_t + g \hat V^{\text{pool}}_t(s_{t+1}) - \hat Q^{\text{pool}}_t(s_t, a_t)\big)}_{e_t,\; E[e_t] \approx 0,\; \text{sd} \approx 1.2} + \underbrace{g\big(\hat V^{\text{pool}}_{t+1}(s_{t+1}) - \hat V^{\text{pool}}_t(s_{t+1})\big)}_{\Delta V_t^{\text{write}} > 0\text{ in mean by Jensen!}}.$$
Fitting $\beta_t$ online via 1D LSTD(0) ($\sum d_j \Delta_j / (\sum d_j (d_j - g \bar d_{j+1}) + 1)$) asks whether the positive write-gain signal $\Delta V_t^{\text{write}}$ rises above the single-row surprise noise $e_t$ within one life.

**Critical paper finding on scaling $S = 6 \to S = 60$ at fixed $g = 0.9$:**
In a random $\text{Dir}(0.3)$ table of $S$ states, the expected discounted future visits to $s_t$ starting from $s_{t+1}$ is $\frac{g}{S(1-g)}$:
- At **$S = 6, g = 0.9$**: $\frac{g}{S(1-g)} = 1.5$, write gain per untried act $\approx +0.4$, $n_{\text{learn}} \le 18$ $\implies$ $\text{SNR} \approx 0.4 / (1.2/\sqrt{18}) \approx 1.4$ (noisy; $\beta$ often flips sign).
- At **$S = 60, g = 0.9$**: $n_{\text{learn}}$ grows $10\times$ to $180$, **but** $\frac{g}{S(1-g)}$ shrinks $10\times$ to **$0.15$**! So write gain shrinks $10\times$ ($\approx +0.04$) while $e_t$ stays $O(1.2)$, dropping $\text{SNR}$ by $\sqrt{10}$ to $\approx 0.45$!
- At **$S = 60, g = 0.99$** (matching the effective horizon to $S$ so $\frac{g}{S(1-g)} = 1.65$): write gain stays $\approx +0.45$ across $180$ untried acts, raising $\text{SNR}$ to $\approx 5.0$!

### 5.2 Pre-registered Rival Predictions (`doubt_critic_v1.py`, before launch)
- **Lead's prediction:** Ties at $S = 6$ (gain $\le +.01$ at 2000); should gain at $S = 60$ if the idea works.
- **My rival prediction:**
  1. **$S = 6, g = 0.9$:** Agree with Lead — `doubt_softmax` ties `pool_softmax` (`.651/.846/.915`, diff $\le +.01$), with noisy $\beta$ (positive on ~65–80% of lives).
  2. **$S = 60, g = 0.9$:** **Disagree with Lead** — because $\frac{g}{S(1-g)} = 0.15$, 1-step lived write gain is buried under $e_t$ noise ($\text{SNR} < 1$), so `doubt_softmax` will **FAIL to gain** ($< +.01$ at 500 and 2000) and $\beta$ will be near 0 / noisy!
### 5.3 Results of `doubt_critic_v2.py` (mlq job `51043`, CUDA)
1. **Zero hand-set $k$ via online empirical Bayes (`eb_pool_sm`):** Method-of-moments repeat-rate estimation ($\hat\alpha_0 = \frac{1-\hat\rho}{\hat\rho - 1/S}$, $\hat k_R = \hat\sigma^2_{\text{within}}/\hat\tau^2_{\text{between}}$) recovered the true prior parameters accurately on every suite (`S=6, dir=0.3`: `kR=0.000, kP=1.87` vs true `0, 1.80`; `S=60, dir=0.3`: `kR=0.000, kP=17.90` vs true `0, 18.0`; `S=60, dir=0.03`: `kR=0.000, kP=1.79` vs true `0, 1.80`), matching fixed-$k$ `pool_sm` on $S=6$ (`.9182` vs `.9155`) and beating it by **`+.0395 ± .0051`** on `S=60, g=0.90` (`.7373` vs `.6978`) and **`+.0513 ± .0045`** on `S=60, g=0.99` (`.7404` vs `.6890`).
2. **Pre-registered predictions on $Q = \hat Q^{\text{pool}} + \beta d$ (starting $\beta_0 = 0$, no optimism, no clip):**
   - **$S=6, g=0.90$:** *Held (both Lead & me).* `eb_doubt_sm` lost (`-.039/-.020/-.013`, $\beta$ med `+0.186`, `>0: 62%`); `eb_doubt_gr` lost (`-.027` vs `eb_pool_gr`). Note that fixed-$k=1$ `doubt_sm` showed a larger apparent $\beta$ (`+0.646`, `>0: 81%`) partly from fake $k_R = 1$ reward-shrinkage drift $+R/(c+1)$ on good acts.
   - **$S=60, g=0.90$ (honest `eb`):**
     - *Softmax (`eb_doubt_sm` vs `eb_pool_sm`):* **My rival prediction held** — tied (`.7405` vs `.7373`, `+.003`, $\beta$ med `+0.034`, `>0: 56%`) because $g/(S(1-g)) = 0.15$.
     - *Noise-free greedy (`eb_doubt_gr` vs `eb_pool_gr`):* **MASSIVE GAIN!** `.2589/.6001/.7198` vs `.2521/.5657/.6656` (**`+.0344` at 500, `+.0542` at 2000**, $\beta$ med `+0.157`, `>0: 80%`), beating even `eb_pool_sm` by `+.093` at $t=500$!
   - **$S=60, g=0.99$ (fact about the body: horizon matched so $g/(S(1-g)) = 1.65$, NOT a method dial):**
     - *Softmax (`eb_doubt_sm` vs `eb_pool_sm`):* **My `>= +.02` prediction FAILED on `dir=0.30` and partially held on `dir=0.03`!** Every single life learned $\beta > 0$ (`100%` on `dir=0.30`, `94%` on `dir=0.03`, $\beta$ med `+0.61`), yet `1/sqrt(c+k)` over-explored at $t=100, 500$ (`-.058/-.062`) and only tied at $t=2000$ on `dir=0.30` (`.7418` vs `.7404`) and gained `+.0131` on `dir=0.03` (`.7514` vs `.7383`).
     - *Noise-free greedy (`eb_doubt_gr` vs `eb_pool_gr`):* **Strong gain on both** (`+.0527` on `dir=0.30`: `.7168` vs `.6641`; `+.0414` on `dir=0.03`: `.7395` vs `.6981`).

### 5.4 Pre-registered Predictions for Free-Shape Count-Bin Critic (`doubt_freeshape_v1.py`, Lead's Drift Check `4a658f82`)
Replace the hand-chosen `1/sqrt(c+k)` shape with 6 unconstrained count-bin weights $b_0, \dots, b_5$ (`c=0, 1, 2, 3–4, 5–9, 10+`), all initialized at `0` and learnt online via 6D LSTD(0) from lived pay (no sign clip, no optimism).
- **Predictions (written before launch):**
  1. *Emergent shape:* Purely from lived pay on `S=60`, $b_0$ ($c=0$) will emerge strictly positive and largest ($b_0 > b_1 > b_5 \approx 0$), because rewards are deterministic after 1 try while `1/sqrt(c+k)` falsely over-valued $c \ge 1$.
  2. *Pay:* Separating $c=0$ from $c \ge 1$ will cut the early over-exploration loss of `eb_doubt_sm` at $t=100, 500$ on `S=60, g=0.99`, and `eb_free_gr` will match or beat `eb_doubt_gr` at $t=2000$ (`.72+` on `S=60, g=0.90` and `g=0.99`) while still beating `eb_pool_gr` by $\ge +.04$!
### 5.5 Results of Free-Shape Count-Bin Critic (`doubt_freeshape_v1.py`, mlq job `51049`, CUDA)
1. **Emergent shape (Prediction 1 — HELD):** Starting from exact zero with no shape formula and no sign clip, lived pay alone learned a decreasing count curve reflecting deterministic rewards + stochastic transitions:
   - `S=6, g=0.90` (`eb_free_gr`, `t=2000`): `bins[0,1,2,3-4,5-9,10+] = [+0.68, +0.08, +0.10, +0.06, +0.06, +0.02]` — cleanly discovering the sharp drop after `c=0`.
   - `S=60, g=0.90` (`eb_free_gr`, `t=2000`): `[+0.24, +0.11, +0.03, +0.08, +0.02, +0.02]`.
2. **Noise-free greedy rescue (Prediction 2 on greedy — HELD on `g=0.90`):**
   - `S=6, g=0.90`: `eb_free_gr` hit `.7775 / .8181` at 500/2000, beating `eb_pool_gr` (`.7519 / .7688`, **`+.0493 ± .0265`** at 2000) and beating hand-shaped `eb_doubt_gr` (`.7415`) by `+.077`.
   - `S=60, g=0.90`: `eb_free_gr` hit `.2364 / .6001 / .7312`, beating `eb_pool_gr` (`.2521 / .5657 / .6656`) by **`+.0345 ± .0098`** at 500 and **`+.0656 ± .0082`** ($8\sigma$) at 2000, beating softmax `eb_pool_sm` by `+.112 / +.093` at 100/500, and tying `eb_pool_sm` (`.7373`) at 2000 (`-.0061 ± .0094`) with zero action noise and zero $\eta$.
3. **Where it FAILED (honest verdict — Prediction 2 FAILED on softmax and on `g=0.99`):**
   - **Against matched softmax (`eb_pool_sm`):** `eb_free_sm` did **not** gain — lost on `S=6` (`-.041 / -.021 / -.014`), tied on `S=60, g=0.90` (`-.024 / +.000 / +.0035 ± .0050`), and lost on `S=60, g=0.99` (`-.043 / -.078 / -.017` on `dir=0.3`, `-.052 / -.086 / -.011` on `dir=0.03`).
   - **Why free-shape collapsed early on `g=0.99` (`-.18` to `-.24` for `eb_free_gr` at 100–500):** At $g=0.99$, all actions share a huge rising global learning-value level (`+3.3` to `+7.5`) from the other 59 states. Because the 6 disjoint one-hot bins lacked a shared intercept, unvisited `bin 5` (`c ≥ 10`) sat at `0.00` while `bins 0–4` sat at `+5.0` to `+7.5`, creating an artificial `-5.0` cliff whenever a good action reached `c = 10` (Item 9 `OnlyContrasts`!). Once subtracted at `t=2000`, the contrast `bins - bin[5]` is still positive at low counts (`[+1.53, +0.57, +0.09, -0.32, -0.01, 0.00]`), confirming the bug was missing level-contrast separation rather than absence of signal.
   - **Bottom line:** Pooling `(mu, count)` across situations from lived pay genuinely discovers the decreasing value of doubt and replaces softmax exploration in a noise-free greedy agent (`+.066` over greedy, tying softmax at 2000 on `S=60, g=0.90` while beating it by `+.093` at 500), **but** as a raw 1-step lived-pay addition on top of softmax it does **not** beat `eb_pool_sm` (`.7373`), and free-shape bins fail at long reach unless level and contrast are separated.

### 5.6 Pre-registered Predictions for Lead's Controls (a), (b), (c) (`doubt_controls_v1.py`, before launch)
Lead's confound hypothesis (`e00df04f`): `V_pool` climbs from `0` early in life when counts are low, so count bins may simply be paid for the climb rather than genuine per-act learning worth.
- **Control (a) — Scrambled counts (`a_scram`):**
  - *Shape:* `a_scram` WILL still show a decreasing bin curve early (`b_0 > b_5`) because global climb correlates with time/low counts.
  - *Pay:* `a_scram` will **fail to match `free`**: on `S=60, g=.9` at $t=2000$, `a_scram` will trail `free` (`.731`) by $\ge .025$ (landing near `.67–.70`), and on `S=6, g=.9` it will lose to `base` (below `.76`), because scrambled bonuses stick permanently to wrong acts and skip truly untried acts. **Falsification bar:** if `a_scram` comes within `.01` of `free`, the mechanism is killed and dropped.
- **Control (b) — No climb (`b1_actcon`, `b2_noclimb`, `b3_shared`):**
  - `b1_actcon` (act-contrast change at $s_2$) and `b2_noclimb` (stripping `g*(mean V_{t+1} - mean V_t)`) will **collapse** both shape and pay back to `base` (`.666` on `S=60`), because in a 60-state table stripping `mean V_{t+1} - mean V_t` removes the genuine rate-gain learning yield $\frac{g}{1-g}\Delta\rho_t$ as well as the climb.
  - `b3_shared` (shared intercept + 5 contrast bins pinning `c>=10` to `0`) will fix `g=0.99`'s `-5` cliff at $t=100, 500$ and push `S=60, g=.99` at $t=2000$ from `.684` to $\ge .73$.
- **Control (c) — Average-pay form (`rho, h`, zero discount $g$):**
  - `c1_avgpure` (pure $r - \rho_{t+1} + h_{t+1} - Q_{\text{avg}}$, no $(L-1)\Delta\rho$) will **not** gain over `c0_avg` (rate climb enters with a minus sign $-\Delta\rho_t$).
  - `c2_avghor` (horizon-free rate yield $y[\text{bin}] = \text{mean}(\rho_{t+1} - \rho_t)$, acting on $Q_{\text{avg}} + (L-1) y[\text{bin}]$ with $L = T - t$, **vanishing identically at $L=1$ end-of-life**, zero discount $g$) will beat `c0_avg` by $\ge +.04$ on `S=6` and $\ge +.06$ on `S=60` (reaching $\ge .73$ at 2000) and beat its own scrambled control `c2_scram` by $\ge .03$.

### 5.7 Results of Lead's Controls (a), (b), (c) (`doubt_controls_v1.py`, mlq job `51058`, CUDA)

| Suite (`T=2000`, greedy) | `base` | `free` | `(a) scram` | `(b1) actcon` | `(b2) noclimb` | `(b3) shared` | `(c0) avg` | `(c1) avgpure` | `(c2) avghor` |
|---|---|---|---|---|---|---|---|---|---|
| `S=6, g=.9` (`n=100`) | `.7688` | `.8181` (`+.049`) | `.8046` (`+.036`, bins `.01`) | `.7896` (`+.021`) | `.8065` (`+.038`, neg) | **`.8343`** (`+.066±.025`) | `.7740` | `.8164` (neg) | `.6575` (`-.111`) |
| `S=60, g=.9` (`n=50`) | `.6656` | **`.7312`** (`+.066±.008`) | `.6806` (`+.015`, flat `-.03`) | `.6687` (`+.003`) | `.6908` (`+.025`, flat) | **`.7212`** (`+.056±.009`) | `.6642` | `.6881` (flat) | `.5170` (`-.149`) |
| `S=60, g=.99` (`n=50`) | `.6641` | `.6841` (`+.020`) | `.6130` (`-.051`, flat `+2.6`) | `.6714` (`+.007`) | `.6974` (`+.033`, `[.18..03]`) | **`.7358`** (`+.072±.009`) | — | — | — |

1. **Control (a) — Scrambled (`a_scram`): SURVIVES DECISIVELY.**
   - Lead's early climb confound *was* real at $t=100$ (`a_scram` showed `+.33` at `g=.9`, `+11.36` at `g=.99` on `bin 0`).
   - By $t=2000$, `a_scram`'s count contrast completely collapsed to zero (`[-.03,-.03,-.07,0,-.03,-.04]` on `S=60 g=.9`; flat `+2.6` on `S=60 g=.99`; `[+.01,+.01,0,0,0,+.01]` on `S=6`), and `a_scram` failed on pay (`+.015` vs `free +.066` on `S=60 g=.9`; **`-.051` vs `b3_shared +.072`** on `S=60 g=.99`). (On `S=6`, transient early jitter broke a few greedy ties even with negative bins in `b2`/`c1`.)
   - Meanwhile `b3_shared` retained a sharp monotone count contrast on all three suites (`S=6 g=.9`: `[+.83,+.08,+.08,+.05,0]`; `S=60 g=.9`: `[+.18,+.04,+.04,+.05,+.02]`; `S=60 g=.99`: `[+1.89,+.86,+.62,+.37,+.13]`, `lvl=+3.68`) and gained `+.056` to `+.072` ($6\text{–}8\sigma$).
2. **Control (b) — No climb:**
   - `b1_actcon` survived weakly on `S=6` (`+.021±.009`, `[+.09,+.06,+.02,+.01,+.01,0]`, zero `t=100` loss) and collapsed on `S=60` (`+.003 / +.007`) as predicted ($s_2 \neq s_t$ 98% of the time).
   - `b2_noclimb` collapsed shape on `S=60 g=.9` (`+.025`, flat), while retaining a small monotone curve `[+.18,+.12,+.12,+.08,+.04,+.03]` and `+.033±.010` at `g=.99` (from local relative-value jumps $h_{t+1}(s_2) - h_t(s_2)$).
   - `b3_shared` fixed `g=.99`'s bin-5 cliff and hit **`.7358`** (`+.072±.009`), confirming the genuine per-act rate-gain signal $\frac{g}{1-g} \Delta\rho_t$ sits cleanly in the count contrast once the shared climb level is absorbed by the intercept.
3. **Control (c) — Average-pay (`rho, h`, zero $g$): FAILED.**
   - `c1_avgpure` went negative on `S=6` (`contr[0]=-.26`, minus sign on $-\Delta\rho_t$) and flat on `S=60` (predicted).
   - `c2_avghor` (multiplying noisy per-bin $\Delta\rho_t$ by remaining life $L = T - t$) **failed badly** (`-.111` on `S=6`, `-.149` on `S=60`; my prediction failed): multiplying noisy 1-sample rate jumps (and negative `c=1` winner's-curse mean reversion `1000*y[1]=-4.42`) by $L = 1900$ blew up the bonus to $\pm 10\text{–}30$.
4. **Answer to Lead's end-of-life question ("what fixes the size of the learnt numbers at the end of a life, when learning is worth nothing more?"):**
   - **Nothing in the discounted LSTD fit does!** In `free` / `b3_shared`, the learnt contrast `contr[0]` is pinned by the hand-chosen discount reach $\frac{g}{S(1-g)}$ (`+.83` at `S=6 g=.9`, `+.18` at `S=60 g=.9`, `+1.89` at `S=60 g=.99`) and stays nonzero at $t = T - 1$ even when 0 turns remain.
   - Only an explicit remaining-life anchor $G(0, w) = 0$ (as in Item 1/20, scaling horizon-free rate yield $y$ by remaining turns $L - 1 \to 0$) sends it to 0 at end-of-life — and `c2_avghor` shows that multiplying noisy lived $\hat y$ by $L$ directly fails without variance control (open problem: how to price finite remaining life without either a fixed discount $g$ or $L$-amplified noise in $\Delta\rho$).

---

## 6. Joining with 339/340 Memory (`u = x' A^-1 x`) and Determinism / No-Go Ablation (`6303edbb`)

### 6.1 Pre-registered Rival Predictions (Written Before Launching Any Run)
1. **Part 1a — `S=60` tables (`join_table_u_v1.py`, `g=.9` & `.99`, smooth polynomial `f(u) = c_1 ũ + c_2 ũ^2 + c_3 ũ^3` with shared intercept `c_0`, all from `0`, `ũ = u/u_0`):**
   - *Full `A`:* Smooth `f(u)` matches or slightly beats the 6 count bins (`b3_shared`: `.721 / .736`), hitting `~.725–.735` at `g=.9` and `~.735–.745` at `g=.99`, and beats `u_scram` decisively.
   - *339 harmonic drop (`r = 6, 20, 60` of `M = 180`):* **Negative rival prediction.** On `M = 180` orthogonal table entries, `r = 6` or `20` collapses the 160+ dropped pairs onto the same background `1/a`, so the `u`-read gain will shrink sharply or die (`r = 6, 20` losing most of the `+.056/.072` gain; `r = 60` partial survival `+.02–.03`).
2. **Part 1b — Shared-feature linear MDP (`join_linear_u_v1.py`, `S=24, A=8, M=12` features, `g=.9`, `T=2000`):**
   - *Full `A`:* Smooth `f(u)` (`u = phi' A^-1 phi`) strictly beats both `base_full` ($\ge +.02$) and per-pair count bins `bins_full` (sharing features across actions eliminates false novelty on already-identified acts), and beats `u_scram`.
   - *339 harmonic drop (`r = 0, 2, 4, 6` of `M = 12`):* Unlike the `M=180` table, `r = 4` and `r = 6` survive (retaining $> 70\%$ of full `A`'s gain over `base_r`), whereas `r = 0` (isotropic `a I`) loses the `u`-gain.
3. **Part 2 — Determinism & No-Go (`join_nogo_det_v1.py`):**
   - *`S=60` (`R ~ N(0,1)`), fixed-order ties + stochastic `P`:* Gain survives $\ge 85\%$ intact (variation comes from `R(s,0)` sign and magnitude, not tie-break luck).
   - *`S=60` (`R ~ N(0,1)`), fixed-order ties + certain `P`:* Both `base` and `u_poly` rise; `u_poly` still gains $\ge +.04$ over `base` (does not rely on unlucky landings).
   - *`S=60` (`R ~ U[0.5, 1.5]`), fixed-order ties + certain `P` (no negative-reward switching, no tie luck, no landing luck):* `u_poly` still wakes up and gains $\ge +.04$ over `base`, because `R(s,0) > 0` lifts `V` above `0` and teaches `f(u_high) > 0` exceeding low-`R` states.
   - *Astra's 0-trap body (`r = s - a^2/2`, `E[s'|a] = b*a`):* **Exact no-go holds** — from `0` everywhere with fixed-order ties, `a_t ≡ 0` and `f(u) ≡ 0` for life (loses `b^2/2` per turn).

### 6.2 Results of Joining with 339/340 Memory (`u = x' A^-1 x`) and Determinism / No-Go Ablation (`mlq` jobs `51091`, `51092`, `51093`, CUDA)

#### Part 1a — `S=60` Tables (`join_table_u_v1.py`, job `51091`, `A=3, M=180, n=50, T=2000`, greedy)

| Method (`T=2000`) | `g=0.90` pay | `Δfull` (`g=.9`) | `g=0.99` pay | `Δfull` (`g=.99`) | Pure `u`-gain (`u_r - base_r`) |
|---|---|---|---|---|---|
| `base_full` (EB neutral) | `.6656 ± .0111` | `0` | `.6641 ± .0111` | `0` | — |
| `bins_full` (`b3_shared`) | **`.7212 ± .0162`** | `+.0556 ± .0092` | **`.7358 ± .0126`** | `+.0717 ± .0087` | — |
| `u_full` (`u = k_p/(c+k_p)`) | `.7014 ± .0132` | `+.0358 ± .0066` | `.6689 ± .0198` | `+.0047 ± .0192` | `+.0358` / `+.0047` |
| `u_scram` (scrambled `u`) | `.6655 ± .0112` | `-.0001 ± .0068` | `.6585 ± .0099` | `-.0056 ± .0079` | `-.0001` / `-.0056` |
| `base_r6` / `u_r6` (339 drop) | `.6982` / `.7021` | `+.0326` / `+.0365` | `.7024` / `.7092` | `+.0382` / `+.0451` | `+.0039` / `+.0068` |
| `base_r20` / `u_r20` (339 drop) | `.6918` / `.6998` | `+.0262` / `+.0342` | `.6980` / `.7110` | `+.0339` / `+.0469` | `+.0080` / `+.0130` |
| `base_r60` / `u_r60` (339 drop) | `.6823` / `.6969` | `+.0167` / `+.0313` | `.6832` / **`.7182`** | `+.0190` / `+.0540` | `+.0146` / `+.0350` |

- **Prediction 1a (full `A`) FAILED to match bins:** Smooth cubic `f(u)` beat `u_scram` (`-.0001` / `-.0056`) cleanly at `g=0.90` (`+.0358`, $5.4\sigma$), **but** trailed `bins_full` by `-.020` at `g=0.90` and collapsed to `+.0047 ± .0192` (`-.067` behind bins) at `g=0.99`.
  - *Why:* Under Dirichlet(`0.3`) transitions on `S=60`, empirical-Bayes `k_p ≈ 18` makes `u = k_p / (c + k_p)` squeeze `c=0` (`1.00`) and `c=1` (`0.947`) within 5%, so a low-degree polynomial cannot resolve the sharp `c=0 → c=1` cliff of noiseless rewards (whereas in 339 drop with fixed `a_0 = 1.0`, `u(0)=1.0` vs `u(1)=0.5`, which is why `u_r60` at `g=0.99` beat `u_full` by `+.049`!).
- **Prediction 1a (339 drop) HELD:** Separating `u_r - base_r` from `base_r`'s own lift (growing background `a_bg` from `1 → 9.1` slows early greedy lock-in by `+.033–.038`), small `r` (`r=6`: `+.004 / +.007`, `r=20`: `+.008 / +.013`) loses most of the `u`-read gain on `M=180` orthogonal pairs, while `r=60` retains `+.015` (`g=.9`) and `+.035` (`g=.99`).

#### Part 1b — Shared-Feature Linear MDP (`join_linear_u_v1.py`, job `51092`, `S=24, A=8 [SA=192], M=12` Dir(0.5) features, `n=50, T=2000`, `opt=1.0701`)

| Method (`T=2000`) | `g=0.90` pay | `Δbase` (`g=.9`) | `g=0.99` pay | `Δbase` (`g=.99`) | Pure `u`-gain (`u_r - base_r`) |
|---|---|---|---|---|---|
| `base_full` (340 full `A`) | `1.0464 ± .1035` | `0` | `1.0448 ± .1034` | `0` | — |
| `bins_full` (per-pair counts) | `1.0221 ± .1021` | `-.0243 ± .0030` | `.8581 ± .0924` | `-.1866 ± .0183` | — |
| `u_full` (`u = phi' A^-1 phi`) | **`1.0492 ± .1040`** | `+.0028 ± .0013` | `1.0295 ± .1025` | `-.0152 ± .0029` | `+.0028` / `-.0152` |
| `u_scram` (scrambled `u`) | `1.0448 ± .1031` | `-.0016 ± .0013` | `1.0148 ± .0986` | `-.0299 ± .0058` | `-.0016` / `-.0299` |
| `base_r0` / `u_r0` (`a I`) | `1.0111` / `1.0156` | `-.0353` / `-.0309` | `1.0084` / `1.0097` | `-.0363` / `-.0351` | `+.0045` / `+.0013` |
| `base_r2` / `u_r2` | `1.0341` / `1.0390` | `-.0123` / `-.0074` | `1.0335` / `1.0232` | `-.0112` / `-.0215` | `+.0049` / `-.0103` |
| `base_r4` / `u_r4` | `1.0392` / `1.0433` | `-.0072` / `-.0031` | `1.0398` / `1.0265` | `-.0049` / `-.0183` | `+.0041` / `-.0133` |
| `base_r6` / `u_r6` | `1.0418` / `1.0456` | `-.0046` / `-.0008` | `1.0417` / `1.0281` | `-.0031` / `-.0167` | `+.0038` / `-.0136` |

- **Prediction 1b — MIXED (beats bins decisively, small gain at `g=.9`, FAILED at `g=.99`):**
  - Per-pair count bins hurt catastrophically (`-.0243`, $-8\sigma$ at `g=.9`; `-.1866`, $-10\sigma$ at `g=.99`) because they treat already-identified actions as novel. Smooth `f(u)` crushed `bins_full` by `+.0271` (`g=.9`) and `+.1714` (`g=.99`) and beat `u_scram` (`+.0044` / `+.0147`).
  - Over `base_full` (which already sits at `1.046` vs `1.070` opt, leaving only `.024` headroom because 12 shared features identify quickly), `u_full` gained a small `+.0028 ± .0013` at `g=0.90` (and survived 339 drop across `r=0,2,4,6` with `+.0038` to `+.0049`, letting `u_r6` match `base_full` at half slots; even `r=0` gained `+.0045` from `||phi||^2 / a_bg` norm variation!).
  - At `g=0.99`, `u_full` **failed** (`-.0152 ± .0029`, losing `-.242` at `t=100` from inflated `w=[+7.1,+0.25,-0.02]` over-exploring once the 12 features were already identified) — the exact same `g=.99` over-pricing of late-life uncertainty across every `r`.

#### Part 2 — Determinism & No-Go Ablation (`join_nogo_det_v1.py`, job `51093`, `S=60, A=3, n=50, T=2000` + Astra 0-trap body)

| Regime (`T=2000`) | `base` pay (`tried`) | `u_poly` pay (`tried`) | `Δbase` | Median `w = [c1, c2, c3, c0]` |
|---|---|---|---|---|
| `1_rand_stoch` (`g=.9`, rand ties, stoch `P`) | `.6656` (`.60`) | `.7014` (`.65`) | `+.0358 ± .0066` | `[-.03, -.00, +.11, +.01]` |
| `2_fix_stoch` (`g=.9`, fixed ties, stoch `P`) | `.6680` (`.60`) | `.7005` (`.65`) | `+.0324 ± .0060` | `[-.12, -.04, +.22, +.08]` |
| `3_fix_detP` (`g=.9`, fixed ties, **certain `P`**) | `.5657` (`.11`) | `.6646` (`.15`) | **`+.0989 ± .0484`** | `[+.42, +.13, -.02, +.01]` |
| `4_fix_detP_R+` (`g=.9`, fixed ties, certain `P`, **all-pos `R~U[.5,1.5]`**) | `.9750` (`.05`) | **`1.1262`** (`.39`) | **`+.1512 ± .0341`** ($4.4\sigma$) | `[+3.76, +2.46, +1.83, +.05]` |
| `5_fix_detP_99` (`g=.99`, fixed ties, certain `P`, `R~N(0,1)`) | `.6101` (`.11`) | `.3152` (`.19`) | **`-.2949 ± .0965`** | `[+.77, -1.44, -1.88, +1.16]` |

- **First variation does NOT depend on tie-breaks or unlucky landings (Predictions 2a–2c HELD at `g=.9`):**
  - Fixing tie order kept **91%** of the gain (`+.0324` vs `+.0358`).
  - Making landings certain nearly **tripled** the gain (`+.0989 ± .0484`, though with larger across-seed variance because deterministic graphs trap `base` on short cycles, `tried=.11`).
  - Removing negative-reward switching too (`4_fix_detP_R+`, `R ~ U[0.5, 1.5]`, fixed ties, certain `P`) gave the **largest** gain of all: `+.1512 ± .0341` ($4.4\sigma$), lifting action coverage from `5%` (`base` stuck forever on `a=0`!) to `39%` (`u_poly`). The first variation comes purely from `R(s,0) > 0` lifting `V` above `0`, teaching `f(u_high) > 0` across states!
- **Cubic collinearity failure on deterministic `P` at `g=.99` (`5_fix_detP_99`, FAILED):** `u_poly` crashed by **`-.2949 ± .0965`**. Because landings are certain, EB drives `k_p → 1e-3`, collapsing `u = k_p/(c+k_p)` onto two points `{0.001, 1.000}`; fitting 3 powers `[u, u^2, u^3]` + intercept to a 2-point support becomes ill-conditioned and flips `f(1) < 0` (`+.77 - 1.44 - 1.88 = -2.55`).
- **Astra's 0-trap no-go (`r = s - a^2/2, E[s'|a] = 0.8 a`, `a ∈ {-1, 0, +1}`, true average opt `b - 0.5 = +0.30`):**
  - *Exact no-go:* Whenever the default greedy act `a=0` produces zero TD surprise (from rest `s_0=0`, or whenever the known reward `s - a^2/2` is not initialized at `0`), `delta_t ≡ 0` and `w_lstd ≡ 0` identically for life (`a_t ≡ 0`, `0/2000` nonzero acts, losing `+0.30`/turn).
  - *Code run starting from `s_0 = +1` with unknown `r`-slope (`m=0`):* Even with that free `delta_1 = +1` shock, `stoch=False` still trapped at `0` for life (`nonzero_acts = 1/2000`, `mean_pay = -0.0002` vs `+0.30` opt). `stoch=True` escaped (`1988/2000`, `mean_pay = +0.2920`) **only** because random `s = ±1` landings plus unknown `m[1,0]` injected `delta = ±1` shocks that happened to exceed `0.5` on `u([s,±1]) > u([s,0])`. Lead's no-go stands: **from 0 everywhere, without a nonzero initial `delta` on the default path (such as `R(s,0) ≠ 0` lifting `V` above `0`), lived-pay `f(u)` stays `0` forever.**

---

## 7. Pay-Shift Invariance Attack & Lived-Row Attribution (`d7b1317e`)

Lead's attack: adding a constant $C$ to every pay changes no best act, so an honest worth of uncertainty must not move. Under zero-prior pooling (`R_hat = Y/(c+k_r)`), shifting pay by $C$ biases unseen pairs by $-C$, so `4_fix_detP_R+` (`+.151`) may just be the pay's zero point.

### 7.1 Pre-registered Rival Predictions (Written Before Launching Any Run)
1. **Unmodified zero-prior shift sweep (`shift_attack_v1.py`, `shift ∈ {-1, 0, +1}`, `g=.9` & `.99`, `S=60` tables & Case 4 `det_P`):**
   - **Lead's attack lands completely on the zero-prior agent:**
     - At `shift = -1`: zero-prior `base` becomes optimistic (`0 > -1`), jumping up sharply in pay and `tried`; `bins` and `u_poly` see negative surprise on unseen pairs, learn **negative** values at `c=0`/`u=1`, try fewer acts, and **reverse** (`Δbase < 0`) on both `S=60` and Case 4.
     - At `shift = +1`: zero-prior `base` becomes pessimistic (`0 < +1`) and drops sharply; `bins` and `u_poly` learn large positive numbers and `Δbase` balloons (`+.15` to `+.25`).
     - Because `base` swings asymmetrically, the raw mean of `Δbase` over `{-1, 0, +1}` stays positive (`+.04–.07`), which would be misleading; only exact shift-invariant forms settle what truly survives.
2. **Exact shift-invariant forms (`shift_invariant_v1.py`, machine-precision invariant to $C$):**
   - **`inv_seen` (shrink unseen $\hat R$ to unbiased EB seen-pair mean $\bar\mu_{\text{seen}}$, LSTD from $t \ge 2$):**
     - `S=60` tables: `base_inv_seen` matches `base(0)` (`.666`). `bins_inv_seen` retains $\ge 80\%$ of `+.056` (`g=.9`) and `+.072` (`g=.99`), and `u_inv_seen` retains $\ge 80\%$ of `+.036` (`g=.9`), each beating its own scrambled control decisively.
     - Case 4 (`det_P, fixed_ties, R ~ U[-.5, +.5]`): `base_inv_seen` unfreezes (`tried` rises from `.05` to `~.12`), so `u_poly`'s `+.151` collapses sharply down to `~.02–.05` at `g=.9` (confirming most of `+.151` was zero-point artifact!).
   - **`inv_rbar` (shrink unseen $\hat R$ to running lived average pay $\bar r_t$) & `inv_rbar_tilde` / `inv_rho_tilde` (subtract $\bar r_t$ or $\rho_t$ in value equation):**
     - `base_inv_rbar` itself gains shift-invariant optimism (`.70–.72` on `S=60`) because $\bar r_t$ climbs above the mean of random actions; extra `bins`/`u` gain over `base_inv_rbar` shrinks near `0` (negative $\delta_R$ cancels positive $\delta_{\text{lvl}}$).
     - Subtracting $\bar r_t$ or $\rho_t$ inside $\tilde\delta_t$ (`inv_rbar_tilde`, `inv_rho_tilde`) subtracts $\Delta\bar r_t/(1-g)$, **killing** the positive contrast and the gain.
   - **Exact 4-way additive attribution ($w = w(\delta_R) + w(\delta_P) + w(\delta_{\text{lvl, write}}) + w(\delta_{\text{lvl, }\mu_0}) + w(\delta_{\text{rel}})$):**
     - Under `inv_seen`, $w(\delta_R) \approx 0$ and $w(\delta_P) \approx 0$; **`> 80%`** of any surviving positive contrast at `c=0`/`u=1` is paid for by `δ_lvl_write` (asymmetric policy-improvement jumps $\Delta\bar V > 0$ when an untried act beats the current greedy act and is adopted, vs zero drop when worse and discarded).

### 7.2 Results & Plain Concession (`mlq` jobs `51148`–`51155`, CUDA)

**Verdict: Lead's attack kills the claim completely.** None of `+.036`, `+.056`, `+.072` (nor `4_fix_detP_R+`'s `+.151`) survive pay-shift invariance. **We drop the claim *"the shape emerged from what learning is worth"* everywhere.**

#### Part A — Unmodified Zero-Prior Shift Sweep (`shift_attack_v1.py`, jobs `51148`–`51151`, unshifted `pay0 = pay - sh`, `n=50, T=2000`)

| Suite | `sh` | `base` (`tried`) | `bins` (`Δ`, `tried`, `f1 [dR, lvl]`) | `u_poly` (`Δ`, `tried`, `f1 [dR, lvl]`) |
|---|---|---|---|---|
| `S=60, g=.9` | `-1` | `+.8065` (`.86`) | `+.5581` (`-.2484`, `.53`, `-2.46 [-2.41, -.09]`) | `+.7518` (`-.0547`, `.73`, `-1.81 [-1.79, -.06]`) |
| `S=60, g=.9` | `0` | `+.6656` (`.60`) | `+.7212` (`+.0556`, `.67`, `+0.18 [+.03, +.13]`) | `+.7014` (`+.0358`, `.65`, `+0.11 [+.02, +.06]`) |
| `S=60, g=.9` | `+1` | `+.3089` (`.41`) | `+.7779` (`+.4690`, `.96`, `+2.62 [+2.33, +.31]`) | `+.7069` (`+.3980`, `.78`, `+1.00 [+.85, +.05]`) |
| `S=60, g=.9` | **AVG** | `+.5937` | `+.6857` (`+.0921 ± .0065`) | `+.7200` (`+.1264 ± .0065`) |
| `S=60, g=.99` | `-1` | `+.8025` (`.86`) | `+.1078` (`-.6948`, `.39`, `-6.88 [-2.73, -4.19]`) | `+.3899` (`-.4126`, `.49`, `-4.44 [-2.21, -1.80]`) |
| `S=60, g=.99` | `0` | `+.6641` (`.60`) | `+.7358` (`+.0717`, `.95`, `+1.89 [+.03, +1.90]`) | `+.6689` (`+.0047`, `.85`, `+0.81 [+.02, +.77]`) |
| `S=60, g=.99` | `+1` | `+.3117` (`.41`) | `+.5559` (`+.2442`, `1.00`, `+10.49 [+4.40, +5.86]`) | `+.1661` (`-.1457`, `1.00`, `+15.43 [+3.04, +12.51]`) |
| `S=60, g=.99` | **AVG** | `+.5928` | `+.4665` (**`-.1263 ± .0125`**) | `+.4083` (**`-.1845 ± .0108`**) |
| `Case 4, g=.9` | `-1` | `+.3347` (`.86`) | `+.2800` (`-.0546`, `.65`, `-6.07 [-5.56, -.26]`) | `+.1338` (`-.2009`, `.33`, `-5.64 [-4.42, -1.10]`) |
| `Case 4, g=.9` | `0` | `+.1961` (`.11`) | `+.2145` (`+.0184`, `.17`, `+0.21 [+.01, +.15]`) | `+.2078` (`+.0117`, `.16`, `+0.25 [+.06, +.17]`) |
| `Case 4, g=.9` | `+1` | `-.0250` (`.05`) | `+.1807` (`+.2057`, `.44`, `+6.63 [+6.23, +.48]`) | `+.1262` (`+.1512`, `.39`, `+8.05 [+7.63, +.39]`) |
| `Case 4, g=.9` | **AVG** | `+.1686` | `+.2251` (`+.0565 ± .0105`) | `+.1559` (**`-.0127 ± .0158`**) |
| `Case 4, g=.99` | `-1` | `+.3387` (`.86`) | `+.2269` (`-.1118`, `.69`, `-24.07 [-13.86, -8.21]`) | `-.0128` (`-.3515`, `.08`, `-40.17 [-7.97, -30.79]`) |
| `Case 4, g=.99` | `0` | `+.1961` (`.10`) | `+.2078` (`+.0117`, `.42`, `+1.47 [-.08, +2.35]`) | `+.0888` (`-.1073`, `.22`, `-0.40 [-.38, -.58]`) |
| `Case 4, g=.99` | `+1` | `-.0250` (`.05`) | `+.1519` (`+.1769`, `.56`, `+22.88 [+14.98, +13.81]`) | `+.1010` (`+.1260`, `.38`, `+40.99 [+24.71, +15.12]`) |
| `Case 4, g=.99` | **AVG** | `+.1699` | `+.1955` (`+.0256 ± .0143`) | `+.0590` (**`-.1109 ± .0151`**) |

- **Lead's prediction confirmed 100%:** At `sh = -1`, `f1` turns strongly negative, trying drops, and every single gain reverses (`-.055` to `-.695`). On `4_fix_detP_R+` (`Case 4, sh=+1`), `dR = +7.63` out of `f1 = +8.05` (95% pure zero-point bias!). At `g=.99`, even the 3-shift average is negative (`-.126` / `-.185` on `S=60`; `-.111` on Case 4).

#### Part B — Exact Shift-Invariant Forms (`shift_invariant_v1.py`, jobs `51152`–`51155`, verified `max|Δpay0| ≤ 3.55e-15`, `max|Δw| ≤ 1.09e-13`)

| Suite | `inv_seen base` | `inv_seen bins` (`scram`) | `inv_seen u_poly` (`scram`) | `inv_rbar base` | `inv_rbar bins / u` (`Δrbar`) | `inv_rbar_tilde bins / u` (`Δrbar`) | `inv_rho_tilde bins / u` (`Δseen`) |
|---|---|---|---|---|---|---|---|
| `S=60, g=.9` | `+.6632` | `+.6713` (`+.008` < scram `+.023`) | `+.6853` (`+.022` v scram `+.011`) | **`+.7788`** (`+.116`) | `-.068 / -.043` | `-.030 / -.028` | `+.019 / +.028` (`f1 -.06/-.03`) |
| `S=60, g=.99` | `+.6639` | `+.3588` (**`-.305`**) | `+.3421` (**`-.322`**) | **`+.7805`** (`+.117`) | `-.398 / -.415` | `-.016 / -.039` | `+.022 / +.001` (`f1 -.03/-.02`) |
| `Case 4, g=.9` | `+.1891` | `+.1530` (**`-.036`**) | `+.0999` (**`-.089`**) | **`+.2936`** (`+.105`) | `-.112 / -.163` | `-.050 / -.067` | `-.021 / -.042` (`f1 -.03/-.07`) |
| `Case 4, g=.99` | `+.1760` | `+.0832` (**`-.093`**) | `+.0629` (**`-.113`**) | **`+.2917`** (`+.116`) | `-.205 / -.226` | `-.069 / -.137` | `-.026 / -.062` (`f1 -.12/-.33`) |

- **My `inv_seen` survival prediction FAILED completely — and the 5-way attribution explains why:**
  - In `inv_seen`, the positive write-value piece `wr` IS present (`S=60 g=.9`: `wr = +0.12`; `S=60 g=.99`: `wr = +0.82`; `Case 4 g=.99`: `wr = +0.82`), **but** estimating the unknown pay zero-point $\mu_0 = \bar\mu_{\text{seen}}$ online creates a negative selection/drift piece `mu0` (`-.08`, `-1.10`, `-3.63`) that cancels or swamps `wr`, sending `f1` to `-0.01 / -0.14 / -3.68` and collapsing pay (`bins` loses to scrambled at `g=.9`, crashes `-.305` at `g=.99`, loses on Case 4).
  - The earlier `sh=0` gains (`+.056`, `+.072`, `+.036`) depended critically on freezing $\mu_0 \equiv 0$ right at the true mean $E[R] = 0$ (zero `mu0` drift). Once the zero point is unknown and must be estimated from lived pay, the LSTD `Q(mu, count)` / `Q(mu, u)` mechanism does **not** survive.
  - Under `inv_rbar`, `inv_rbar_tilde`, and `inv_rho_tilde`, LSTD `bins`/`u_poly` learn negative `f1` and lose (or sit below `inv_seen` scrambled `+.023`).
- **Incidental observation (not a worth-of-uncertainty claim):** Plain greedy `inv_rbar base` (zero bonus, zero LSTD, zero noise, shift-invariant to $10^{-15}$, simply shrinking unseen $\hat R$ to running average lived pay $\bar r_t$) hit **`.779 / .781`** on `S=60` (`+.116` over `inv_seen base`, beating tuned softmax `.737`) and **`.294 / .292`** on Case 4 (`+.105 / +.116`). This is NOT learned worth of uncertainty — it is a shift-invariant optimistic prior (assuming untried acts equal current running average pay $\bar r_t$, which rises above the mean of random acts once good acts are found).

---

## 8. Attack on "Untried = Running Average Pay" (`inv_rbar`) & "Unknown = $\rho$" (`8703741f`)

Lead's reading: `inv_rbar` is **optimism by selection** (untried acts are believed to pay the running average earned by chosen acts, which rises above the true mean of untried acts as choices improve). It is shift- and scale-invariant with zero extra parameters, **and it is a false belief**.

### 8.1 Pre-registered Rival Predictions (Written Before Launching Any Run)
1. **Question 1 — Where `inv_rbar` wins vs where it LOSES (`rbar_grid_v1.py`):**
   - *Exact scale invariance (`×0.1, ×1, ×10`):* `inv_rbar`, `inv_rho`, `inv_seen`, and seen-pay quantiles are invariant to `< 1e-12` under positive pay rescaling (confirmed numerically).
   - *Wins:* On `S=60, A=3` (`g=.9/.99`), `S=60, A=10`, and **most-acts-worse-than-average** (`Exp(1)-1`, rare jackpots `10% +3 / 90% 0`), `inv_rbar` beats `inv_seen` decisively (`+.10` to `+.25`), beats best tuned hindsight softmax on `S=60, A=3`, and tracks the best fixed seen-pay quantile (`q75–q90`).
   - *LOSES #1 — Small bodies (`S=6, A=3` and `S=6, A=10`, `g=.9/.99`):* With only 18–60 pairs over 2000 turns, `inv_rbar` stops exploring a state as soon as its first act exceeds $\bar r_t$, so it **loses** to best tuned hindsight softmax and high fixed quantiles (`q90/q95`).
   - *LOSES #2 — Most acts better than average (`-(Exp(1)-1)`, rare cliffs `10% -3 / 90% 0`):* `inv_rbar` loses to `inv_seen` or gains near zero, because untried acts carry negative tail risk while most acts are already near the top.
2. **Question 2 — Post-discovery cost & Ruinous rows (`rbar_ruin_v1.py`):**
   - *Cost once everything is known (`c >= 1` everywhere):* On noiseless rewards (`k_r → 1e-4`), late-life cost is `~0`. On **noisy** rewards (`y = R + N(0,1)`) with heterogeneous state baselines (`mu_s ~ N(0, 3)`), shrinking low-count suboptimal acts in poor states UP toward $\bar r_t$ pulls them above optimal acts, causing persistent re-pulls and measurable late-life loss over `inv_seen`.
   - *Ruinous row #1 — Many-cliffs body (`S=60, A=10` and `S=6, A=20`: 1 act `+1`, 1 act `0`, remaining acts `-10`):* **`inv_rho` is catastrophically ruinous** (keeps stepping into `-10` cliffs whenever a state plays `0 < rho`, losing `1–3/turn`!), and **`inv_rbar` loses badly** to `inv_seen` and best tuned softmax (each `-10` cliff brakes $\bar r_t < 0$ temporarily, then as soon as $\bar r_t > 0$ it steps into the next `-10` cliff!).
   - *Ruinous row #2 — Heterogeneous state baselines (`S=60, A=10`, `mu_s ~ N(0, 3)` + `eps ~ N(0, 1)`):* `inv_rbar` and `inv_rho` over-explore poor states and under-explore rich states, **losing decisively** to best tuned hindsight softmax (and `inv_seen` + softmax).
3. **Question 3 — Derivation vs Coincidence ("unknown = $\rho$" in average pay):**
   - **Verdict: COINCIDENCE (zero-prior shrinkage on global-centered pay $\tilde R = R - \rho$), NOT a derivation from Bayes / the one objective.**
   - *Smallest separating body (`S=2, A=2`, deterministic alternation `s_hi <-> s_lo`):* `s_hi: (+10, +100)`, `s_lo: (0, -100)`, `opt = +50.0`. Both `inv_rho` and `inv_rbar` see $\rho = \bar r = +5$ after visiting `a_0` in both states, so they **ALWAYS** jump into the `-100` trap in `s_lo` (`0 < +5`) and **NEVER** try the `+100` jackpot in `s_hi` (`+10 > +5`), suffering **linear regret `45/turn` forever** (pay `+5.0` vs `+50.0`)!
   - *Separating `inv_rho` from `inv_rbar` (`S=2, A=10`: `s_hi = +10`, `s_lo: a0=0, a1..a9=-100`, and `S=1, A=10`: `a0=+1, a1=+2, a2..a9=-50`):* `inv_rho` steps into all cliffs immediately; `inv_rbar` self-brakes after one cliff (missing `+2` forever on `S=1`, and spacing out cliffs on `S=2`).

### 8.2 Results (`mlq` jobs `51199`–`51204`, `51215`–`51217`, CUDA)

#### Q1 — Grid, Scaling, and Skews (`rbar_grid_v1.py`, `T=2000, n=50`, pay/scale)

- **Exact scale invariance verified (`scale ∈ {0.1, 1.0, 10.0}`):** `max|Δ(pay/scale)|`: `seen 5.55e-16`, `rbar 1.22e-15`, `rho 9.99e-16`, `q90 7.77e-16` (`S60_A3_g90` gave `+.7788` identically at `0.1` and `10.0`).

| Body (`opt`) | `seen` | `rbar` (`Δseen`) | `rho` | Best `q` (`q*`) | `sm_best` | `rbar - sm` / `rbar - q*` |
|---|---|---|---|---|---|---|
| `S6, A3, g=.9` (`1.015`) | `.824` | `.951` (`+.127`) | `.962` | **`.996`** (`q95`) | `.982` | `-.031` / `-.045` |
| `S6, A3, g=.99` (`1.018`) | `.821` | `.949` (`+.128`) | `.961` | **`1.002`** (`q90`) | `.984` | `-.035` / `-.053` |
| `S6, A10, g=.9` (`1.591`) | `.898` | `1.443` (`+.545`) | `1.505` | **`1.510`** (`q95`) | `1.433` | `+.009` / `-.067` |
| `S6, A10, g=.99` (`1.592`) | `.911` | `1.441` (`+.530`) | `1.510` | **`1.511`** (`q95`) | `1.446` | `-.005` / `-.070` |
| `S60, A3, g=.9` (`0.885`) | `.663` | `.779` (`+.116`) | `.800` | **`.805`** (`q90`) | `.738` | `+.041` / `-.027` |
| `S60, A3, g=.99` (`0.885`) | `.664` | `.781` (`+.117`) | `.800` | **`.807`** (`q90`) | — | — / `-.027` |
| `S60, A10, g=.9` (`1.531`) | `.755` | `1.102` (`+.347`) | `1.134` | **`1.193`** (`q90`) | `.985` | `+.118` / `-.090` |
| `S60, A10, g=.99` (`1.531`) | `.753` | `1.097` (`+.344`) | `1.133` | **`1.197`** (`q90`) | `1.017` | `+.080` / `-.100` |
| `S60, A3, pos_skew` (`.884`) | `.684` | `.765` (`+.081`) | `.778` | **`.787`** (`q95`) | `.721` | `+.044` / `-.022` |
| `S60, A3, neg_skew` (`.673`) | `.528` | `.603` (`+.075`) | `.617` | **`.620`** (`q75`) | `.575` | `+.028` / `-.017` |
| `S60, A3, rare_jackpot` (`1.055`) | `.915` | **`.925`** (`+.010`) | `.922` | `.905` (`q95`) | — | — / `+.020` |
| `S60, A10, pos_skew` (`1.988`) | `.958` | `1.396` (`+.438`) | `1.467` | **`1.502`** (`q95`) | `1.203` | `+.193` / `-.106` |
| `S60, A10, neg_skew` (`.899`) | `.550` | `.712` (`+.162`) | `.678` | **`.750`** (`q75`) | — | — / `-.038` |

- **Verdict on Q1:** Lead's reading ("optimism by selection") is confirmed. `rbar` beats `seen` on every homogeneous body (`+.075` to `+.545`, including `neg_skew`, where my loss prediction failed) and beats `sm_best` on large homogeneous bodies (`+.028` to `+.193`), **but** loses to `sm_best` on small `S=6, A=3` (`-.031 / -.035`) and **loses to fixed high seen-pay quantiles (`q75/q90/q95`) on 12 of 13 homogeneous rows** (`-.017` to `-.106`).

#### Q2 — Cost Once Known & Ruinous Rows (`rbar_ruin_v1.py`, jobs `51204`, `51215`–`51217`)

- **Q2a — Once everything is known (`c ≥ 1` prefill, `T=4000`, `S=6, A=3`):**
  - Noiseless: **zero cost** (`seen = rbar = rho = q90 = +1.0046`, `late = +1.0061`, `Δ = 0.0000`).
  - Noisy (`noise = 1.0`): **no penalty — slight gain** (`homogeneous`: `rbar +.949` v `seen +.930`, `Δ = +.019 ± .007`; `heterogeneous mu_s ~ N(0,3)`: `rbar +1.932` v `seen +1.894`, `Δ = +.038 ± .035`, `Δlate = +.052`, `rbar - sm = +.012`). Optimistic shrinkage rescues good arms that took one unlucky noisy draw; my noisy-hetero post-discovery loss prediction failed.
- **Q2b — Ruinous rows (`n=25, T=2000`):**
  - **`Q2b_manycliffs_S60_A10`** (1 `+1`, 1 `0`, 8 cliffs `-10`, `opt=+1.00`): `seen -.331`, `rbar -.344` (`Δ = -.013`, self-braked because cliffs drove `rbar < 0`, beat `sm_best -.400`), **`rho -1.673` (`Δ = -1.342 ± .020`, `tried 1.00` — RUINOUS!)**, **`q90 -1.635` (`Δ = -1.304`, `tried .99` — RUINOUS!)**.
  - **`Q2b_manycliffs_S6_A20`** (`S=6` small enough that finding `+1` pays off over `T=2000`): `seen -2.803` (`tried .26`), `rbar +.314` (`+3.12`), `rho +.397` (`late +.997`), `sm_best -.112`.
  - **`Q2b_hetero_S60_A10`** (`mu_s ~ N(0,3) + eps`, `opt=+1.835`): `seen +.377`, `rbar +.639` (`+.262`), **`rbar` LOSES to `sm_best +.713` (`-.074 ± .038`)**, `q90 +.930`, `rho +1.056`.

#### Q3 — Derivation vs Coincidence & Smallest Separating Bodies (`rbar_ruin_v1.py`, job `51215`)

- **Verdict: COINCIDENCE, not a derivation from the one objective.** In average pay, $h(s) = \max_a [(R(s,a)-\rho) + P h(s)]$ measures a *state's* excess pay over global $\rho$; setting an untried pair's excess pay to $0$ ("unknown = $\rho$") conflates state wealth with action novelty and ignores cliff costs and remaining life.
- **Smallest separating bodies:**
  1. **`S=2, A=2` alternating (`s_hi: +10/+100`, `s_lo: 0/-100`, `opt=+50.0`, fixed ties):** Separates both exact `unknown = rho` and `unknown = rbar` from Bayes (`sm_best +49.82`). After seeing `a_0` in both states, exact $\rho = \bar r = +5$, so in `s_lo` (`0 < +5`) they jump into `-100`, and in `s_hi` (`+10 > +5`) they **never try `+100`**, getting **`+4.95` (`late +5.00`) vs `opt +50.0` (`-45/turn` linear regret forever!)**. *(Code note: 1-step-lagged `rho_{t-1}=+10` at `t=2` broke the tie and hit `+49.86`; exact current fixed-point `rho_2 = +5` traps at `+5.0` identically to `rbar`.)*
  2. **`S=2, A=10` alternating (`s_hi: +10`, `s_lo: 0` + 9 cliffs `-100`, `opt=+5.0`):** Separates `rho` from `rbar` — at `T=100`, `seen = +4.00` (1 cliff), `rbar = +2.00` (`Δ = -2.00`, 3 cliffs — self-brakes when `rbar < 0` then re-triggers), **`rho = -4.00` (`Δ = -8.00`, all 9 cliffs immediately!)**; by `T=2000`, both `rbar` and `rho` hit all 9 cliffs (`+4.55` vs `seen +4.95`, `Δ = -0.40`).
  3. **`S=1, A=10` bandit (`+1, +2, 8×-50`, `opt=+2.0`):** `rbar` freezes after cliffs and misses `+2` (`+1.43`, `late +1.52`, same as `seen`), whereas `rho` pays all 8 cliffs then finds `+2` (`+1.76`, `late +2.00`).

---

## 9. Memory Burst Diagnosis & Forecast-Score Tangent Rule (`3be88a42`)

### 9.1 Part 1 Diagnosis (`diag_v3_burst.py` job `51223`, `probe_pay_burst.py` job `51225`) & Pre-registered Guesses

**Part 1 — Exact cause of `net_belief_v3.py` (`H=64, r=64`) early burst (`0.2642` first half, `pay = 2.9964`):**
- **Not the 1% floor (`fl = 0` at every peak burst; `t < 20` is only `1.8%` of first-half error)** and **not `tanh` nonlinearity (`nonlin = 0.01–0.07`)**.
- **Single culprit: Answer 17 (pay) + one shared luck `s2` + `r = 64` cross-covariance through shared `W1`:**
  - Across the 18 unscaled answers, median std spans `0.0156` (answer 17, pay) to `1.7146` (velocities) — a **`110×` std (`12,000×` variance) mismatch**.
  - Under `r = 64`, answers `0..16` average **`0.1035`** (already 21% better than `r = 18`'s `0.1313` and 28% better than Adam's `.143`), while **pay (`g = 17`) alone explodes to `2.9964`** across all 16 lives (`[1.17 .. 5.59]`, `27×` worse than `r = 18`'s `0.1101`, peaking at `t = 122..1020` with single-turn `nerr` up to `441`, `s2 ≈ 0.08–0.11`, `d ≈ 4e-4..1.1e-3`, `a ≈ 1.3–4.7`).
  - *Mechanism (`probe_pay_burst.py` on `e = 2`):* On `t = 0`, `fl = 1` sets `s2 = 0.0101` at `t = 1`, loading `|B_on_17| = 13.19` into `B`. With `r = 18`, the 18 slots are immediately taken by loud velocity directions and drop pay's cross-terms (`|dm17_crosstalk| = 0.0001–0.0004`). With `r = 64`, `B` retains 3–4 turns of all 18 rows simultaneously, keeping strong cross-precision between shared `W1` and pay's private `(W0_17, W2_17)`. Because one shared `s2 ≈ 0.10` (`440×` pay's true variance) leaves velocity gradients `100×` larger than pay's gradient, velocity misses kick pay's private weights via `B` by `|dm17_crosstalk| = 0.058–0.191` (`500–950×` larger than `r = 18`, exceeding `|dm17_self|`!), inflating `|W0_17|, |W2_17|` to `4–6×` their true norm (`.17–.21` vs `.047/.029`).

**Part 2 — Derivation (one forecast score $\mathcal{L}_T = \frac{1}{2}\sum_t (e_t^\top S_t^{-1} e_t + \log\det S_t)$ with $A_t = a_t I + B_t^\top B_t$):**
- **Exact:** Mean-tangent recurrence $u_t^{(\psi)} = (I - K_t J_t) u_{t-1}^{(\psi)} + (A_t^+)^{-1}[J_t^\top (\partial_\psi R^{-1}) e_t^+ - (\partial_\psi A_{t-1})\Delta m_t]$ (for linear $f$), identity $S_t^{-1} e_t = R^{-1}(e_t - J_t \Delta m_t)$, Hellmann-Feynman eigenvalue tangents $\dot\mu_k^{(\psi)} = \hat r_k^\top (\partial_\psi A_t^+) \hat r_k$ computed in $O((r+G)^2)$ from $Q$, exact chain rule through harmonic drop + drift for $(\dot a_t^{(\psi)}, \dot\lambda_{t,i}^{(\psi)})$, and exact gradient $g_t^{(\psi)} = -(S_t^{-1} e_t)^\top J_t u_{t-1}^{(\psi)} + \frac{1}{2}[\operatorname{tr}(S_t^{-1} \dot S_t^{(\psi)}) - (S_t^{-1} e_t)^\top \dot S_t^{(\psi)} (S_t^{-1} e_t)]$ + PSD Fisher/observed curvature $C_t = \frac{1}{2}(F_t + M_t)$ ($\mathbb{E}[C_t] = F_t$, zero floor/window/rate).
- **Dropped:** (i) Second derivative $\nabla_m^2 f$ (zero for linear models; neglected for the `tanh` net); (ii) Eigenvector rotation tangents $\partial_\psi \hat b_{t,i}$ of $B_t$ (exact at $r = 0$ and on fixed eigenaxes; dropped for rotating $r > 0$ so only $r+1$ eigenvalue tangent scalars are carried alongside the one tangent vector $u_t^{(\psi)} \in \mathbb{R}^P$); (iii) In the per-answer-luck variant (`tang_Gs`), the $G-1$ individual contrast mean-tangents beyond the shared overall luck tangent $u^{(s)}$.

**Part 3 — Pre-registered Guesses (Written Before Running):**
1. *Finite-difference check:* Exact (`< 1e-7`) at `r = 0`; `10–30%` relative discrepancy at `r = 4` from dropped eigenvector rotation.
2. *200 made-up lives (`learnt_scales_v1.py`, `M=20, T=3000`):* At `d = 0`, tangent rule cuts `343`'s excess over `told` by `≥ 50%` (within `15–25%` of `told`); at steady `d ∈ {1e-4, 1e-3, 1e-2}` and `sd ∈ {0.1, 1, 3}`, stays within `5–15%` of `told`, beating `343` at small `d` and extreme `sd`. Possible weakness: slower initial decay from neutral `d_0` at `d = 0`, and slight bias when `some = 1` (3 of 20 directions moving).
3. *Real HalfCheetah (`H=64`, unscaled answers, `r = 0, 18, 64`):*
   - `tang_1s` (one shared luck `s^2`): **will STILL suffer the `pay17` cross-talk burst at `r = 64`** (`first half ~0.20–0.26`, `second half ~0.070`).
   - `tang_Gs` (per-answer luck $s_g^2$ from the same forecast score + dimensionless head coordinates so all 18 heads share one scale-free forgetting ratio $\ell$): **cures the `r = 64` pay burst** (`pay < 0.12`), giving **`r = 64` first half `~0.10–0.115` and second half `~0.065–0.072`** (beating Adam's best `.143 / .087` on BOTH halves!).

### 9.2 Results (`mlq` jobs `51227`–`51229`, `51243`–`51250`, `51254`–`51260`, CUDA)

#### Finite-Difference Check (`tangent_scales_v1.py fd`, job `51227`, `M=20, T=40, d=1e-2, s2=0.5`)
- `r = 0`: `rel_err(u_d) = 3.36e-9`, `rel_err(u_s) = 1.36e-9`, `score_grad_d rel = 9.06e-10`, `score_grad_s rel = 8.10e-10` (**exact**).
- `r = 4` (dropping eigenvector rotation $\partial_\psi \hat b_i$): `rel_err(u_d) = 0.82`, `rel_err(u_s) = 0.25`, `score_grad_d` within **`5.7%`** (`+1.047` v `+1.111`), `score_grad_s` within **`1.2%`** (`+3.697` v `+3.654`).
- `r = 19`: `score_grad_d` within **`1.7%`**, `score_grad_s` within **`0.12%`**.

#### 200 Made-Up Lives (`learnt_scales_v1.py` setup, `M=20, n=200, T=3000, p=3`; `tang2` = unit prior `I_2` + Jeffreys-transported `H_data`)

| True `(d, r, some, sd)` | Oracle `told` | `tang` (no transp., `v1`) | `tang` (buggy transp. on `I_2`) | **`tang2` (`I_2 + H_data` transp.)** | `343` | `tang2` learnt `d` [10%, 90%], `s2` |
|---|---|---|---|---|---|---|
| `0, r=4, some=0, sd=1` | `16.2 ± .8` | `33.7 ± .8` | `17.7 ± .7` | **`20.1 ± .7`** (`-78%` excess v 343) | `33.7 ± .9` | `7.5e-6 [5e-6, 1e-5]`, `s2=1.1` |
| `0, r=0, some=0, sd=1` | `44.2 ± 2.9` | `32.8 ± 1.3` | `27.8 ± 1.6` | **`25.4 ± 1.3`** | `33.8 ± 1.3` | `1.1e-5 [6e-6, 2e-5]`, `s2=1.0` |
| `0, r=19, some=0, sd=1` | `10.6 ± .4` | — | — | **`18.3 ± .5`** (`-67%` excess v 343) | `34.0 ± .7` | `7.3e-6 [4e-6, 1e-5]`, `s2=1.1` |
| `1e-4, r=4, some=0, sd=1` | `31.4 ± .7` | `40.5 ± .8` | `43.2 ± 2.0` | **`33.5 ± .7`** (`+6.7%` v told) | `40.6 ± .9` | `1.1e-4 [1e-4, 1e-4]`, `s2=1.0` |
| `1e-3, r=4, some=0, sd=1` | `88.2 ± 1.0` | `90.5 ± 1.0` | `205.9 ± 20.1` | **`90.6 ± 1.0`** (`+2.7%` v told) | `90.4 ± 1.0` | `9.7e-4 [9e-4, 1e-3]`, `s2=1.0` |
| `1e-2, r=4, some=0, sd=1` | `471.2 ± 3.2` | `473.4 ± 3.3` | — | **`481.6 ± 3.3`** (`+2.2%` v told) | `473.4 ± 3.2` | `9.1e-3 [9e-3, 1e-2]`, `s2=1.3` |
| `1e-3, r=4, some=0, sd=.1` | `52.5 ± .7` | `53.2 ± .7` | `518.7 ± 47.1` | **`53.7 ± .7`** (`+2.3%` v told) | `53.4 ± .8` | `9.1e-4 [8e-4, 1e-3]`, `s2=.036` |
| `1e-3, r=4, some=0, sd=3` | `195.1 ± 2.7` | `242.5 ± 2.7` | `206.3 ± 2.6` | **`208.1 ± 2.5`** (`+6.7%` v told) | `207.7 ± 2.6` | `1.1e-3 [1e-3, 1e-3]`, `s2=9.1` |

- **Two real curvature-transport lessons:** (1) Plain cumulative `H` without transport freezes `d` at `1/T ≈ 3.3e-4` on `d=0` (`33.7`, matching `343`) and slows `sd=3.0` (`242.5`); (2) Transporting total `H` (including unit prior `I_2`) shrinks `H < 1` on negative steps, causing a runaway plunge to `1e-13` on `d=1e-3` (`205.9`, `sd=0.1: 518.7`). Separating `I_2 + H_data` and transporting only `H_data` by `exp(0.25*(Δη − Δζ))` (`tang2`) eliminates both failures with zero floor, window, or rate.

#### Real HalfCheetah Rows (`H=64`, 16 lives, 6000 turns, answers unscaled, causal one-pass)

| Method (`H=64`, unscaled except Adam) | First half mean (med) | Second half mean (med) | Pay (1st / 2nd) | Learnt scales (`d`/`l`, `s`, `a`) |
|---|---|---|---|---|
| Adam best (past-spread scaled, 347) | `.143` | `.087` | — | — |
| `v3` (`r=18`, 343, 1 luck) | `.1301` (`.1276`) | `.0883` (`.0864`) | `.110 / .076` | — |
| `v3` (`r=64`, 343, 1 luck) | `.2642` (`.2584`) | `.0702` (`.0689`) | `2.996 / .101` | — |
| `tang_1s` (`r=0`, 1 luck, `51245`) | `.1427` (`.1368`) | `.0978` (`.0928`) | `.122 / .095` | `d=1.2e-11`, `s2=.093`, `a=406` |
| `tang_1s` (`r=18`, 1 luck, `51247`) | `.1274` (`.1223`) | `.0897` (`.0882`) | `.111 / .090` | `d=1.4e-12`, `s2=.086`, `a=302` |
| `tang_1s` (`r=64`, 1 luck, `51249`) | **`.3261`** (`.2710`) | **`.1280`** (`.0954`) | **`4.085 / 1.084`** | `d=4.3e-13`, `s2=.069`, `a=173` |
| **`tang_Gs_v2` (`r=0`, 18 lucks, `51258`)** | **`.1324`** (`.1267`) | `.0988` (`.0965`) | `.117 / .100` | `l=1.2e-10`, `s17=.021`, `s15=.35`, `a=54` |
| **`tang_Gs_v2` (`r=18`, 18 lucks, `51259`)** | **`.1198`** (`.1139`) | `.0898` (`.0887`) | `.106 / .092` | `l=1.5e-10`, `s17=.021`, `s15=.34`, `a=41` |
| **`tang_Gs_v2` (`r=64`, 18 lucks, `51260`)** | **`.1028`** (**`.0978`**) | **`.0714`** (**`.0689`**) | **`.203 / .077`** | `l=1.1e-10`, `s17=.021`, `s15=.32`, `a=24` |

- **Verdict:** (1) `tang_1s` confirms replacing 343 alone does **not** cure `r=64`'s burst when one shared luck covers 18 answers spanning `12,000×` in variance (`pay 4.085`). (2) `tang_Gs_v2` (per-answer luck $s_g^2$ from the same forecast score + dimensionless head coordinates) cures the burst (`pay 2.996 → .203` 1st half, `.101 → .077` 2nd half), cutting `r=64` first half by **61%** vs `v3` (`.1028` v `.2642`) and beating Adam's best (`.143 / .087`) by **-28% first half** and **-18% second half**, with no floor, window, or rate. (Caveat: `r=64` 1st-half pay `.203` still slightly exceeds `r=18`'s `.106`, and learnt `l ≈ 1e-10` treats HalfCheetah as near-stationary, trailing `v3`'s `.0702` by `.0012` in 2nd-half mean while tying median `.0689`.)

---

## 10. Whole Agent: 354 Memory + Belief-as-State Average-Pay Worth (`a1ab0b3b`)

### 10.1 Pre-registered Guesses (Written Before Launching Any Run)
1. **HalfCheetah `l → 1e-10` lock-or-truth check (`hc_lock_check_v1.py`, `H=64, r=64`):**
   - Birth values `l_0 ∈ {1e-4, 1.0, 100.0}` will all converge to `l < 1e-8` and matching MSE (`.103 / .071`), showing it is **truth for the forecast score $\mathcal{L}_T$**, not a lock — though fixed `l = 1e-4` may edge out `1e-10` slightly in 2nd-half MSE if `tanh` bending acts like small effective drift.
2. **Whole agent on drifting linear arms (`whole_agent_v1.py main`, `K=3` [safe varied pay + 2 OU-drifting arms in $\mathbb{R}^3$], 354 memory with learnt $(d, s^2)$, zero bonus/luck/reach):**
   - *Shift invariance (`±1`):* Exact to `< 1e-12` (zero change in any act or figure).
   - *Emergent renewal:* `h_u` (reading believed pay `m'x` and `u = x' A^-1 x`) will learn a **negative** weight on `u_a`, spontaneously try slightly-worse-at-once stale arms, beat `pay_only`, `h_no_u`, and `h_u_scram`, capturing `35–65%` of the gap between `pay_only` and hindsight `ucb_best` (standing in for the ideal alongside `oracle_th`).
   - *Landing vs fresh contexts:* `h_u` will capture a **larger** gap share with persistent contexts ($\rho_x = 0.5$) than fresh i.i.d. contexts ($\rho_x = 0$), where `h_xu` (including `tr(A^-1)`) will beat plain `h_u`.
   - *Expected weakness:* Early transient (`t < 500`) while 354's $(d, s^2)$ and `h`/`B_a` settle may trail `ucb_best` or dip slightly below `pay_only`.
3. **Where it will NOT start & variety needed (`whole_agent_v1.py nostart`):**
   - With constant safe pay `k_t ≡ 0.5` (stale arms start at `0 < 0.5` and never look best at once): `h_u` will **not start (`0%` of gap)**. Widening variety (`narrow [0.2, 0.55]` → `spread [-0.2, 0.8]`) will lift gap share from `0%` → `25–50%` → `50–70%`.
4. **Where one scalar variance `u = x' A^-1 x` fails (`whole_agent_v1.py aniso`, 353's break):**
   - `D = 2` with frequent $e_1$ (80%), rare $e_2$ (5%), and mixed probe $(e_1+e_2)/\sqrt{2}$ (15%): `h_u` treats equal `u` on $e_1$ and $e_2$ alike (over-probing useless $e_2$ and under-probing valuable $e_1$), trailing `h_cov` (full covariance entries of $A^{-1}$ + $x$), and `h_xu` will still trail `h_cov` on the ambiguous probe direction.

### 10.2 Results (`mlq` jobs `51274`–`51276`, `51281`–`51284`, `51289`–`51291`)

#### HalfCheetah Lock-or-Truth Check (`hc_lock_check_v1.py`, `H=64, r=64`, jobs `51274`–`51276`) — **LOCK CONFIRMED (guess failed)**

| Setting (`tang_Gs_v2`, `r=64`) | 1st half (pay) | 2nd half (pay) | `NLL/t` 1st / 2nd | Final `l` (`a`) |
|---|---|---|---|---|
| `birth l0 = 1e+02` | `.1529` (`.730`) | `.0837` (`.161`) | `-9.12 / -17.09` | `2.0e-13` (`22.2`) |
| `birth l0 = 1.0` (`51260`) | `.1028` (`.203`) | `.0714` (`.077`) | — | `1.1e-10` (`24.4`) |
| `birth l0 = 1e-04` | `.1084` (`.128`) | `.0751` (`.074`) | `-14.46 / -18.49` | `1.9e-05` (`16.0`) |
| **`fixed l = 1e-04`** | `.1057` (`.130`) | **`.0696` (`.066`)** | **`-14.61 / -19.01`** | `1e-04` (`6.15`) |
| **`fixed l = 1e-03`** | **`.1023` (`.127`)** | **`.0665` (`.057`)** | **`-14.51 / -19.10`** | `1e-03` (`1.70`) |
| `fixed l = 1e-10` | `.1089` (`.129`) | `.0778` (`.080`) | `-14.41 / -18.32` | `1e-10` (`24.1`) |

- **Verdict:** HalfCheetah's `l → 1e-10` IS a real lock: different births end at `2e-13`, `1.1e-10`, and `1.9e-5`, while fixed `l = 1e-4` and `1e-3` beat `1e-10` on BOTH MSE (`.0665` v `.0778`, `pay .057` v `.080`) and exact Gaussian forecast score `NLL/t` (`-19.10` v `-18.32`). Once early overshoot drives `l` small, `g_eta = O(l)` cannot climb back against the unit prior `1.0` in `1 + H_data`.

#### Whole Agent: 354 Memory + Belief-as-State Average-Pay `h` (`whole_agent_v1.py`, `whole_agent_v2.py`, `n=100, T=5000`, exact `±1` pay-shift invariance `max|Δpay| = 0.00e+00`)

Stand-ins for the ideal: `ucb_best` (same 354 memory + hindsight-tuned `β√u`) and unreachable `oracle_th` (true $\theta_{t,a}$ every turn). `h_u_scram` in `v2` uses batch-rolled `u` from another life (fixing `v1`'s linear-invariant column swap for `K_arm=2`).

| Body (gap `ucb - pay_only`) | `pay_only` | `h_no_u` | `h_u_scram` | `h_u` (`w_u`) | `h_xu` / `h_cov` | `sm_best` | `ucb_best` | `oracle` |
|---|---|---|---|---|---|---|---|---|
| `NOSTART_k=0.5` (`+.256`) | `.5000` | — | — | `.5000` (`0%`, `[0,0]`) | `.5000` (`0%`) | — | `.7563` | `.8618` |
| `NARROW_LAND r=2` (`+.339`) | `.3750` | `.3750` (`0%`) | `.3985` (`+7±5%`) | **`.6410`** (**`+79±2%`**, `[-.52,-.65]`) | `.6341` / `.6243` | `.6929` (`+94%`) | `.7137` | `.8083` |
| `NARROW_LAND r=0` (`+.331`) | `.3750` | — | `.3908` (`+5±5%`) | **`.6073`** (**`+70±2%`**, `[-2.89,-1.36]`) | — | — | `.7062` | — |
| `NARROW_FRESH r=2` (`+.338`) | `.3750` | `.3750` (`0%`) | `.4199` (`+13±5%`) | **`.6294`** (**`+75±3%`**, `[-.52,-.68]`) | `.6284` (`+75%`) | `.6920` (`+94%`) | `.7129` | `.8085` |
| `SPREAD_LAND r=2` (`+.006`) | **`.7009`** | `.6852` (`-.016`) | `.6694` (`-.031`) | `.6722` (`-.029`, `[-.44,-.47]`) | `.6450` (`-.056`) | `.7000` (`-.001`) | `.7073` | `.7951` |
| `ANISO 80/5/15` (`+.240`) | `.2499` | `.2530` (`+1%`) | `.2578` (`+3±3%`) | `.3010` (`+21±3%`, `[.00]`) | `h_x_u .325` / **`h_cov .382` (`+55±4%`)** | `.4426` (`+80%`) | `.4903` | `.5469` |

- **353's one-variance failure shown cleanly (`ANISO`, 80% `e1`, 5% `e2`, 15% probe `(e1+e2)/√2`):**
  - `h_u` collapses from `.410` (500) to `.301` (5000) with `w_u = [0.00]` and `try(e1, e2, pr) = (.06, .07, .06)` (cannot separate frequent `e1` from rare `e2`).
  - `h_x_u` partially separates (`try = .14, .06, .09`, `+31%`), while **`h_cov`** (`x, m'x, C_11, C_12, C_22, u`) learns **`w(C_11, C_12, C_22) = [-1.36, -0.24, -0.18]`** (`7.5×` stronger weight on frequent `C_11` than rare `C_22`!), hits **`.3816` (`+55% ± 4%`, `2.6×` `h_u`)**, and tries `e1` `4×` more than useless `e2` (`try = .37, .09, .20`, whereas hindsight `ucb(1.0)` blindly tries `e2` `.56` > `e1` `.44`).
- **Honest failures:** (1) When `pay_only` already explores (`SPREAD_LAND`, gap `.006`), linear `h` hurts (`-.016` to `-.056`) because true `h` is even/convex in signed `m'x` and noisy `B_a` perturbs close choices; (2) `h_u` / `h_cov` still trail best hindsight softmax (`sm_best`) by `.05–.06` across `NARROW` and `ANISO`; (3) Constant `k=0.5` confirms zero start (`0%`); (4) On HalfCheetah, 354's `l` locks (`1e-10`) before we fix that lock — **not ready for HalfCheetah yet**.

---

## 11. Fixing the Two Faults: Direct-$l$ Belief (No Lock) & Bent Worth vs Shared Belief Landing (`cd0f7e92`)

### 11.1 Pre-registered Guesses (Written Before Launching Any Run)
1. **Part 1 — Direct-$l$ (and direct-$v = s^2$) belief on $[0, \infty)$ with gain/precision averaged over $p(l)$ (`direct_l_scales_v1.py`):**
   - *Design:* Carry exact tangents in $l$ directly ($\partial_l$, NOT $l\partial_l$, so the score slope at $l=0$ is finite and nonzero) and luck $v = s^2$ directly. Maintain truncated-Gaussian natural-parameter beliefs $p_t(l) = \mathcal{N}_+(\mu_l, h_l^{-1})$ on $[0, \infty)$ (zero prior $h_0=0, b_0=0$ so birth $l_0$ only sets step 0; Fisher-metric curvature transport $\rho(l; v_{\text{post}}) = (l + v_{\text{post}}^2)^{-3/2}(1+l)^{-1/2}$ for $l$ and $v^{-2}$ for $v$ so past steps keep equal sample weight across scale moves) and average the post-drift precision across $Q = 5$ exact quantiles of $p_t(l)$ (no point read as certain).
   - *FD check:* Exact (`< 1e-8`) at `r = 0` including AT `l = 0`; `< 10%` score-gradient error at `r = 4, 19`.
   - *200 made-up lives (`M=20, T=3000`):* At `d = 0, r = 4`, loss `≤ 20.1` (guess `17.5–19.8` vs `told 16.2`); at steady `d ∈ {1e-4, 1e-3, 1e-2}` and `sd ∈ {0.1, 1, 3}`, within `3–8%` of `told`.
   - *Real HalfCheetah (`H=64, r=64` and `r=18`, births `l_0 ∈ {100, 1, 1e-4}`):* All three births converge to the same `l` within `2–3×` (around `3e-4..2e-3`), curing the lock; `r = 64` reaches 2nd half `0.066–0.068` (matching fixed `l=1e-3`'s `.0665`) and 1st half `0.102–0.108`; `r = 18` improves 2nd half from `.0898` to `0.084–0.087`. Risk: early large nonlinear `tanh` errors could push `l` high transiently and raise 1st-half pay slightly (`0.13–0.18`).
2. **Part 2 — Separating Suspect A (bent $h = \max_a q_a$) vs Suspect B (355 shared belief landing) (`whole_agent_v3.py`):**
   - *My bet:* **Suspect B (`lin_shared`)** is the main cause of `SPREAD_LAND`'s harm (`-.029`), recovering to `0.698–0.703` (no harm, `h_no_u ≈ 0.700–0.701`) by eliminating `90` noisy `B_all` weights on `k_next`/`x_next`.
   - **Suspect A (`bent_q`: $q_a(s) = (\hat r_a(s) - \rho) + \theta_a^\top[1, f(s)]$, exact SARSA-LSTD, pay centred)** alone cuts `SPREAD_LAND` harm roughly in half (`0.688–0.697`), with slightly higher variance than shared landing early on `NARROW` and `ANISO`.
   - **`bent_shared` (A + B)** does no harm on `SPREAD_LAND` (`0.700–0.705`), keeps `≥ +75–82%` on `NARROW_LAND` (`r=2` and `r=0`), `≥ +75%` on `NARROW_FRESH`, and `≥ +55–65%` on `ANISO` `h_cov`.
   - *Controls:* Exact `0.00e+00` shift invariance (`±1`) on all variants; `h_no_u` and cross-life `h_u_scram` near `0%` (`±10%`) on `NARROW` and `ANISO`, and `~0.700` on `SPREAD_LAND`.
3. **Part 3 — Scoring direct-$l$ tangents (and `+ Var(d) u_d u_d'`) on 358's `surprise_write_v1.py` bodies (`68b318ff`, `surprise_direct_l_v1.py`):**
   - *Guesses before running:*
     - At `d = 0, J = 0` (`1500-3000`): direct-$d$ tangents close **most (>75%) of `one`'s `60.1 → bank 7.4` gap**, landing around **`8–15`** (end rate `~1e-6`), confirming the lead's explanation that carrying the tangents $(m', C')$ is the needed part.
     - At steady `d = 1e-4, J = 0` and `d = 1e-2, J = 0`: `dir_l` matches `bank` within `5–10%` on `1500-3000`.
     - At **`d = 0, J = 1` (single jump at `T/2 = 1500`)**: **failure prediction** — because pure cumulative $h_d$ has accumulated $O(1500^4)$ curvature during the stationary first half, `dir_l` will react **more slowly** to the sudden jump at $T/2$ and **trail `bank`** on `1500-3000` (and slightly at `d = 1e-4, J = 1`).
     - **`+ Var(d) u_d u_d'` column (`dir_l+v`):** modest improvement early (`0-300`, when $\operatorname{Var}(d)$ is large), near-neutral on `1500-3000` at steady `d` (where $\operatorname{Var}(d)$ is small), and small help on jumps only if `Var(d)` stays nontrivial.

### 11.2 Results (`mlq` jobs `51300`, `51312`–`51316`, `51341`–`51351`, `51355`–`51357`)

#### Part 1 — Direct-$l$ & Direct-$v$ Belief on $[0, \infty)$ (`direct_l_scales_v1.py`, `direct_l_scales_v2.py`)
- **FD check AT `l = 0` (`51300`):** `l0 = 0, r = 0`: `g_l anal = +110.6281`, `fd = +110.6282` (`rel 2.6e-7`), `g_v rel 2.1e-10`; `l0 = 0.01, r = 0`: `9.97e-11` (**exact**); `r = 4, 19`: `g_l` within `5.7–15%`, `g_v` within `0.1–1.2%`.
- **Two lessons caught along the way:** (1) Transporting `h` upward (`rat > 1`) invents fake certainty and blows up (`v1` NaN on synthetic; `l = 1.1` on HC), while one-sided `rat <= 1` leaks `h` on noise fluctuations (`21.2` v `20.1`). Pure Bayesian natural-parameter accumulation `H += C, b += C*theta - g` (`v2`, zero ratchet/floor/window/rate) eliminates both. (2) On HalfCheetah (`G = 18`), holding `S_t` fixed in `g_v = 0.5*(1 - et*invS_e)/v` conflated observation noise with weight uncertainty `J A^-1 J'`, letting `l0 = 100` collapse `s17 → 0.001` and trap `l = 1.1`. Exact observation-noise derivative `g_v = 0.5*(invS_diag - invS_e^2)/v` (`v2`) cured that trap.
- **200 made-up lives (`direct_l_scales_v2.py`, `51342`–`51345`, exact 2×2 joint `(l, v)`):**
  - `d = 0, r = 4`: **`21.1 ± 0.8`** (`told 16.2`, `l = 2.4e-7 [2e-7, 4e-7], v = 1.00`) — **honest miss by `1.0` vs `tang2`'s `20.1 ± 0.7`** (flat improper prior on `[0, inf)` over-forgets in the first ~20 turns despite `30×` tighter final `l`); `d = 0, r = 0`: `26.5 ± 1.4` (`told 44.2`); `d = 0, r = 19`: `20.1 ± 0.6` (`told 10.6`).
  - Steady `r = 4`: `d = 1e-4`: `35.4 ± 0.8` (`told 31.4`, `l = 9.8e-5`); `d = 1e-3`: **`91.0 ± 1.0`** (`told 88.2`, `l = 9.5e-4, v = 1.00`); `d = 1e-2`: **`476.2 ± 3.2`** (`told 471.2`, beats `tang2` `481.6`, `l = 9.4e-3`); `sd = 0.1`: `55.2 ± 0.8` (`v = 0.026`); `sd = 3.0`: **`205.2 ± 2.6`** (`told 195.1`, `v = 8.9`, beats both `tang2` `208.1` and `343` `207.7`).
  - **Birth invariance (`d = 1e-3, r = 4`):** `l0 = 100`: `90.7 ± 1.0` (`l = 9.6e-4`); `l0 = 1`: `91.0 ± 1.0` (`l = 9.5e-4`); `l0 = 1e-4`: `91.6 ± 1.1` (`l = 9.5e-4`) — **identical across 6 decades!**
- **Real HalfCheetah (`H = 64`, unscaled answers, `direct_l_scales_v2.py`, `51346`–`51351`):**

| Setting (`v2`, direct `l` + exact `g_v`) | 1st half (pay) | 2nd half (pay) | `NLL/t` 1st / 2nd | Final `l` [10%, 90%] (`a`) |
|---|---|---|---|---|
| `r = 64, l0 = 1e+02` (`51346`) | `.2260` (`2.135`) | `.0781` (`.181`) | `-12.21 / -21.06` | `9.5e-4 [7e-4, 1e-3]` (`1.90`) |
| **`r = 64, l0 = 1.0`** (`51347`) | **`.0985` (`.136`)** | **`.0658` (`.052`)** | **`-18.81 / -22.12`** | **`2.7e-4 [2e-4, 8e-4]`** (`3.57`) |
| **`r = 64, l0 = 1e-04`** (`51348`) | **`.0983` (`.091`)** | **`.0675` (`.055`)** | **`-18.55 / -21.83`** | **`2.3e-4 [7e-5, 6e-4]`** (`4.52`) |
| `r = 18, l0 = 1e+02` (`51349`) | `.1299` (`.106`) | **`.0785` (`.064`)** | `-9.42 / -20.37` | `5.5e-4 [4e-4, 1e-3]` (`3.13`) |
| **`r = 18, l0 = 1.0`** (`51350`) | **`.1166` (`.095`)** | **`.0781` (`.066`)** | `-16.52 / -20.18` | `2.6e-4 [1e-4, 4e-4]` (`5.24`) |
| **`r = 18, l0 = 1e-04`** (`51351`) | **`.1191` (`.100`)** | **`.0809` (`.070`)** | `-16.29 / -19.82` | `2.3e-4 [2e-4, 4e-4]` (`5.57`) |

  - **Verdict:** Lock is cured: `r = 64` (`l0 = 1`) reaches **`.0658`** (pay `.052`, `NLL/t -22.12`) by itself, beating fixed `l = 1e-3` (`.0665`, pay `.057`, `-19.10`), and `r = 18` beats Adam's best (`.143 / .087`) on BOTH halves across all three births (`.0781–.0809`, down from `tang_Gs_v2`'s `.0898`). Honest remaining weakness: `r = 64, l0 = 100` drops `10^5×` to `9.5e-4` (no lock), but has an early pay transient (`2.135`, 1st `.2260`) and ends `3.5×` higher (`2nd .0781` vs `.0658/.0675`).

#### Part 2 — Separating Suspect A (Bent `h = max_a q_a`) vs Suspect B (355 Shared Belief Landing) (`whole_agent_v3.py`, `51312`–`51316`, `51341`)
Exact `±1` pay-shift invariance (`max|Δpay| < 1e-11`) verified on all 4 architectures and all 6 bodies; `NOSTART (k=0.5)` gives `0.5000` (`0%`) on all 4.

| Body (`n=100, T=5000`) | `pay_only` | `lin_joint` (`v2`) | **`lin_shared` (B)** | `bent_q` (A) | **`bent_shared` (A+B)** | `sm_best` / `ucb_best` |
|---|---|---|---|---|---|---|
| **`SPREAD_LAND`** (`h_u` / `h_no_u`) | **`.7009`** | `.6715` / `.6740` | **`.6985`** / **`.7001`** | `.5999` / `.6247` | **`.6995`** / **`.7006`** | `.7000` / `.7073` |
| **`NARROW_LAND r=2`** (`h_u` / `scram`) | `.3750` | `+78%` / `+7%` | **`+89±2%` (`.6756`)** / `+23%` | `+59±4%` / `+21%` | **`+86±2%` (`.6667`)** / `+22%` | `+94%` / `.7137` |
| **`NARROW_LAND r=0`** (`h_u` / `scram`) | `.3750` | `+73%` / `+5%` | **`+79±2%` (`.6376`)** / `+24%` | `+54±4%` / `+15%` | **`+79±2%` (`.6360`)** / `+23%` | `+92%` / `.7062` |
| **`NARROW_FRESH r=2`** (`h_u` / `scram`) | `.3750` | `+76%` / `+13%` | **`+85±2%` (`.6637`)** / `+20%` | `+58±4%` / `+26%` | **`+84±2%` (`.6603`)** / `+26%` | `+94%` / `.7129` |
| **`ANISO 80/5/15`** (`h_cov` / `h_u` / `scram`) | `.2499` | `+53%` / `+22%` / `+0%` | **`+51±5%` (`.3724`)** / `+25%` / `+10%` | `+52±5%` / `+36%` / `+8%` | **`+52±5%` (`.3746`)** / `+27%` / `+9%` | `+80%` / `.4903` |

- **Verdict:** **Suspect B (noisy per-act landing `B_all`) caused >92% of the `SPREAD_LAND` harm.** 355's shared belief landing (`lin_shared` and `bent_shared`) eliminates the `SPREAD_LAND` harm (`.6985/.6995` vs `pay_only .7009`, within `0.7 SE`, `h_no_u .7001/.7006`), jumps `NARROW_LAND` to **`+89%` / `+86%`** (`+79%` at `r=0`, `+85%` fresh), and preserves `ANISO`'s `h_cov` gain (`+51–52%`, `w(C11,C22) = [-1.50, -.28]` / `[-1.72, -.28]`, `try = (.34,.11,.21)` / `(.39,.17,.24)`). `bent_q` alone fails badly on `SPREAD_LAND` (`.5999`) from per-act `θ_a` noise. Note: `h_no_u = 0%` on all `NARROW`/`ANISO` bodies for `lin_shared`/`bent_shared`; cross-life `h_u_scram` rises to `+20–26%` on `NARROW` (`sub = .12–.15` vs true `h_u`'s `.03–.04`) from random noise occasionally triggering arm tries.

#### Part 3 — 358's Exact Bodies (`surprise_direct_l_v1.py`, `51355`–`51357`, `M=20, n=100, T=3000, G=19`)

| Body (`d, J`) | `0-300` (`told / bank / one / dir_l / dir_l+v`) | `300-1500` | `1500-3000` | End rate (`bank / one / dir_l`) |
|---|---|---|---|---|
| **`0, 0`** (`l0=1`) | `169.8 / 170.7 / 205.5 / 222.6 / 222.1` | `17.2 / 18.1 / 78.1 / 28.8 / 27.7` | **`7.0 / 7.7 / 65.4 / 11.5 / 11.0`** | `2.9e-7 / 5.9e-5 / 5.0e-7` |
| `0, 0` (`l0=100 / 1e-4`) | `266.2 / 217.1` (`dir_l`) | `30.4 / 28.6` | **`11.7 / 11.5`** (`+v: 11.1 / 11.0`) | `5.1e-7 / 5.0e-7` |
| **`1e-4, 0`** | `179.1 / 180.1 / 207.9 / 225.8 / 225.4` | `129.8 / 131.1 / 139.1 / 131.6 / 131.2` | **`160.8 / 160.9 / 162.3 / 161.1 / 161.1`** | `1.0e-4 / 1.1e-4 / 1.0e-4` |
| **`1e-2, 0`** | `706.0 / 708.0 / 713.3 / 731.1 / 731.0` | `2401.9 / 2402.0 / 2407.6 / 2402.9 / 2402.8` | **`2993.1 / 2993.1 / 2997.9 / 2993.3 / 2993.3`** | `1.0e-2 / 1.0e-2 / 9.9e-3` |
| **`0, 1` (jump)** | `169.8 / 170.7 / 205.5 / 222.6 / 222.1` | `17.2 / 18.1 / 78.1 / 28.8 / 27.7` | **`7709.9 / 567.3 / 591.5 / 1690.2 / 1358.4`** | `3.8e-4 / 2.0e-4 / 3.5e-5` |
| **`1e-4, 1` (jump)** | `179.1 / 180.1 / 207.9 / 225.8 / 225.4` | `129.8 / 131.1 / 139.1 / 131.6 / 131.2` | **`729.0 / 543.4 / 592.1 / 681.9 / 655.2`** | `4.4e-4 / 2.6e-4 / 2.5e-4` |

- **Verdict:** Lead's explanation holds: direct-$d$ tangents close **93.4% (`11.5`) / 94.3% (`11.0`)** of `one`'s `65.4 → 7.7` gap at `d=0`, match `bank` to `0.2` at `d=1e-4` and `1e-2`, and converge identically across `l0 ∈ {100, 1, 1e-4}`. **Honest failures:** (1) On jumps (`0, 1` and `1e-4, 1`), quadratic curvature $h \sim 1500^4$ from the stationary first half slows recovery vs `bank`/`one` (`1690` v `567`/`592`), though `+ Var(d) u_d u_d'` (`dir_l+v`) cuts `d=0, J=1` loss by **`-332 ± 8` (`-20%`, `1358.4`)** and helps in every cell; (2) Flat improper prior on `[0, inf)` over-forgets in `0-300` (`222` v `bank 171`).

---

## 12. Cheap Switching Memory: Secants vs Tangents, Shared Slots, and HalfCheetah (`d10335b5`)

### 12.1 Pre-registered Guesses (Written Before Launching Any Run)
0. **Why `lin_shared:h_u_scram` gave `+23%` on `NARROW_LAND` (`scram_diag_v1.py`):**
   - Noise-driven deadlock breaking: on `NARROW_LAND`, `pay_only` (`0%`) never wakes a dormant arm (`m = 0 < k`). Finite-sample noise in `(w_u, B_sh_diff)` driven by `u_scram` exceeds `k` in ~30–50% of lives (`sub = 0.14` vs true `h_u`'s `0.03`), waking an arm once so `pay_only` can then exploit it. Replacing `u_scram` with i.i.d. noise of matching scale will give a similar `+15–30%` gain, confirming `+23%` is random deadlock-breaking noise, not knowledge.
1. **Item 1 — Cheap switching on `change_law_v3`'s 7 bodies (`cheap_switch_v1.py`, adaptive rates & adaptive $h$ by forecast evidence only, no hand grid):**
   - Exact forecast-score gradient `g_h = (Z_stay - Z_jump)/Z_t`, `C_h = g_h^2` (convex in $h \in [0, 1]$, zero extra memories) will NOT confirm birth `h_0 = 0.5` on `no change` (dropping `< 3e-3`, loss `< 15` vs 362's `1071`).
   - **`tang_sw` ($K = 2$: direct-$d$ tangent tracking version + adaptive shock version, 20× fewer memories than `change_law_v3`):** within `10%` of `change_law_v3` on `5–6/7` bodies (matching `0`, `1e-4`, `1e-2`; `one jump` `~210–235` v `205.5`; `1e-4 + jump` `~350–380` v `342.8`; `ten jumps` `~950–1050` v `919.7`), risking `10–20%` excess on `ten small jumps` or `no change` (`~9–11` v `7.5`).
   - **`sec_K` ($K = 2, 3, 4$ kept versions with secant forecast-score rate moves, ZERO tangents):** `sec_2` will fail (`> 15%` excess) on intermediate steady rates (`1e-4, 1e-2`) or `ten small jumps` because a 2-point chord from `0` to `1` is too wide/noisy; `sec_3` reaches within `10%` on `5–6/7` bodies; **`sec_4` ($K = 4$, 10× cheaper)** reaches within `10%` on all `7/7` bodies and beats `tang_sw` on `0-300` and `no change` (`~8` v `7.5`).
2. **Item 2 — Shared background & slots (`shared_slots_v1.py`, 1 shared orthonormal basis $U \in \mathbb{R}^{r \times M}$ + $K$ means + $K(r+1)$ scalars, exact forward-KL projection):**
   - At `r = 19`, sharing one eigenbasis $U$ across versions costs `< 3–5%` vs independent per-version $C_k$ on all 7 bodies (eigenspaces align on the same $x_t$ stream). At `r = 4`, isotropic `M = 20` loses `10–25%` vs `r = 19` while still beating non-switching `bank` by `> 2×` on `one jump`.
3. **Item 3 — HalfCheetah (`r = 18` and `r = 64`, per-life spread, births `100, 1, 1e-4`, `hc_switch_v1.py`):**
   - **Does switching matter on 2nd-half MSE? NO** (within `±0.002` of non-switching `direct_l_scales_v2`: `~.065–.067` at `r = 64`, `~.077–.080` at `r = 18`), because MuJoCo physics does not jump across episode restarts (`load_hc` skips reset transitions; only posture resets every 1,000 turns).
   - **Where switching WILL help:** curing `r = 64, l0 = 100`'s 1st-half failure (`0.2260 → ~0.105–0.125`, beating Adam `.143` across ALL 3 births) and bringing all 3 births' 2nd-half MSE within `0.002` of each other (per-life `SE ~ 0.001–0.003`).

### 12.2 Measurements Recorded Before Course Correction (`51399`, `51408`–`51410`, `51428`–`51429`, `51436`–`51438`, `51442`–`51444`, `51456`–`51458`, `51469`–`51477`)
- **Shuffled-uncertainty `+23%` diagnosis (`scram_diag_v1.py`, `51399`):** Pure i.i.d. noise `u_iid` woke `0/100` lives (`+0.00`, `.3750`). `lin_shared:h_u_scram` woke `54/100` lives (`.5211`, `sub = .140`) and left `46/100` dormant (`.3742`). Cause: `u_scram` shares the same `+d` idle time trend as real `u`, so `B_sh[0]` learns `+d` while untried `B_sh[1] = 0` creates a fake `B_sh_diff = -d` prior; random `w_h[u] < 0` in half the lives breaks the `m = 0` deadlock (a 50/50 trend coin-flip, vs true `h_u`'s `100/100` awake, `.6756`, `sub = .034`).
- **Item 1 (`cheap_switch_v2.py`, `51408`–`51410`, `M=20, n=48, T=3000`, `1500-3000`):**
  - `tang2` (2 full memories + direct-$d$ tangents + Jeffreys adaptive $h$) vs `sw40` (40 memories): `no_change` `11.1` v `7.5`; `d=1e-4` `163.9` v `163.2`; `d=1e-2` `2991.9` v `2986.4`; `one_jump` `209.5` v `205.5`; `1e-4+jump` `343.4` v `342.8`; `ten_jumps` `919.3` v `919.7`; `ten_small (J=.3)` `290.5` v `264.4`. Escapes birth `h0 = 0.5` identically (`11.1` / `209.5`). Pure secants `sec2/3/4` fail on `no_change` (`77.3 / 43.7 / 47.8`).
- **Item 2 (`shared_slots_v1.py`, `51428`–`51429`):** Sharing ONE orthonormal slot basis $U$ across both versions (`tang2_sh r=19`) costs only `0.0–1.8%` vs 2 full memories across all 7 bodies (`11.3 / 163.9 / 2992.3 / 212.7 / 347.2 / 932.7 / 295.2`; even `r=0` gets `282.8` on `one_jump` v `bank 607.5`).
- **3-version cast (`shared_slots_v2.py`, `51469`–`51471`; `hc_switch_v1/v2.py`, `51436`–`51438`, `51442`–`51444`, `51456`–`51458`, `51472`–`51477`):**
  - On `M=20`: `3v_sh r=19` drops `no_change` to `9.6` (`P(sw)=0.00`), `1e-4: 163.6`, `1e-2: 2986.7`, `one_jump: 248.8`, `1e-4+jump: 380.7`, `ten_jumps: 936.1`, `ten_small: 279.6`.
  - **Real HalfCheetah (`H=64`, per-life mean ± SE over 16 lives):**
    - `K=1` non-switching (`51436`–`51438`, `51442`–`51444`): `r=64 l0=1`: `0.0969±.0020 / 0.0660±.0024` (`NLL -22.07`); `l0=1e-4`: `0.1015±.0031 / 0.0706±.0026`; `l0=100`: `0.2168±.0123 / 0.0785±.0021`. `r=18` all births: `0.1317/0.0822`, `0.1164/0.0792`, `0.1187/0.0815` (`SE .002–.003`).
    - `K=2` pure Gaussian switching (`51456`–`51458`, `r=18`): **FAILS** (`2nd = 0.1328–0.1558`, `NLL -13.1..-15.9` v `-20.1`): HalfCheetah foot-contact outliers trigger `w_1 = 1` every ~15–50 turns, driving `h → 0.02–0.07`, `l_1 → 0.26–4.4`, `v_bg_1 ~ 750`, polluting `v_bg_0` (`a0 → 0.004`).
    - `3v` cast (`51472`–`51477`): `r=64 l0=1` (`P(sw)=0.00`, `.0965±.0021 / .0662±.0024`), `r=64 l0=100` (`P(sw)=0.00`, `.2178 / .0785`), `r=18` (`P(sw)=0.00–0.06`, `.0815 / .0790 / .0824`), **BUT `r=64 l0=1e-4` STILL fails** (`P(sw)=0.56`, `2nd = 0.1116±.0098`) — confirming lead's course correction that a hand-cast `h=0` protector is both unprincipled and fragile when rare luck (foot contacts) has no law of its own.

---

## 13. Alike Versions with Priced Merging and Symmetric Rare-Change / Rare-Luck Laws (`f39d9595`)

### 13.1 Pre-registered Guesses (Written Before Launching Any Run)
- **Architecture (`alike_merge_v1.py`):** All $K$ versions identical in type and role (starting from 1 version at birth!). Every live version spawns 3 symmetric explanations on each row (`normal`: prob $1 - p_J - p_O$, `rare change`: prob $p_J$, change $+d_{\text{big}}$, `rare luck`: prob $p_O$, luck $+r_{\text{big}}$). Carried weight tangents $(\dot w^{(J)}, \dot w^{(O)})$ let **later rows** separate rare change from rare luck via exact forecast-score gradients $(g_{p_J}, g_{p_O})$. When live children $> K$, greedily merge the pair minimizing Astra's exact log-det pair-merge cost $\frac{1}{2}((w_i+w_j)\log\det V_{ij} - w_i\log\det C_i - w_j\log\det C_j)$.
- **Remaining constants (all 10×-tested):** budget `K ∈ {2, 3, 4}`, birth steady rate `d0_birth = 1e-3`, birth rare prob `p0_birth = 1e-2`, birth rare variances `d_big0 = 1.0`, `r_big0 = 100.0`, integral cap `p_max = 0.45`, quadrature `Q_NODES = 5`.
- **Guesses on the 9 bodies (`1500-3000`, `M=20, n=48, T=3000`):**
  1. `no_change`: `alike K=2,3,4` beats our cast `tang2` (`11.1`) and lands at `8–10` (`p_J, p_O → ~5e-4`, "never changes" emerges by itself!).
  2. `d=1e-4` and `d=1e-2`: within `1–3%` of `sw40` (`163–166`, `2986–2995`).
  3. 4 jump bodies (`one_jump`, `1e-4+jump`, `ten_jumps`, `ten_small`): `alike K=2` within `5–15%` of `sw40` (`one_jump ~210–235`); `K=3,4` slightly better (`5–10%` closer) by holding `normal`, `jump`, and `outlier` alive simultaneously across 2 turns. Risk: if `p_J` decays tightly before turn 1500, `one_jump` could lose `10–25%` vs `tang2`.
  4. **`rare_luck` (NEW: `d0=0`, 2% outliers `sigma_O=10`, NO jumps):** `sw40` fails catastrophically (`300–900` v `told_all ~7.5`); `alike K=2,3,4` crushes `sw40` by `> 10×` (`10–25`, learning `p_O ≈ 0.02, p_J < 2e-3, r_big ≈ 80–120`).
  5. **`luck+jumps` (NEW: `d0=0`, 5 jumps `J=1` + 2% outliers `sigma_O=10`):** `sw40` loses `700–1200`; `alike K=2,3,4` learns both `p_O ≈ 0.02` and `p_J ≈ 0.002`, scoring `450–600` (`30–50%` under `sw40`, vs `told_all ~420`).
  6. **10× constant sweep:** `< 10–15%` movement on `no_change`, `one_jump`, `rare_luck` across 10× shifts of `d0_birth`, `p0_birth`, `r_big0`, `Q_NODES`; largest sensitivity (`15–30%`) on `d_big0 = 0.1` on `one_jump` and early `0-300` at `p0_birth = 0.1`.

### 13.2 `alike_merge_v1.py` Results (`51509`–`51512`, `51524`, `51525`) & Diagnosis of Two Exact Bugs
- **On the 7 original bodies (`1500-3000`, `n=48, M=20`):**
  - `no_change`: `K=2/3/4 = 9.1` (`sw40 7.5`, beats cast `tang2 11.1` and `3v 9.6`; `pJ=5.7e-6, pO=1.0e-5, d=2.2e-7`, `0-300: 181`).
  - `d=1e-4`: `163.7/163.8` (`sw40 163.2`, `1.00×`). `d=1e-2`: `2986.7/2986.8` (`sw40 2986.4`, `1.00×`).
  - `one_jump`: **`204.1 / 204.8 / 203.4`** (`0.99× sw40 205.5`, beats cast `209.5` and `3v 248.8`; `pJ=3.4e-4, pO=1.1e-5`).
  - `1e-4+jump`: **`341.1 / 340.3 / 340.2`** (`0.99× sw40 342.8`, beats cast `343.4` and `3v 380.7`).
  - `ten_jumps`: **`827.3 / 823.3 / 822.6`** (**`0.89–0.90× sw40 919.7`**, only `+22` above `toldA 800.4`!).
  - `ten_small (J=0.3)`: `298.7 / 298.7 / 298.6` (`1.13× sw40 264.4`, `pJ=5.7e-6`, `dB=12`).
- **On the 2 new rare-luck bodies (`51512`, `51524`, `51525`):**
  - `rare_luck` (`p_out=0.02, sig_out=10`): `sw40 2235.9`, `bank 1653.8`, `toldA 6.7`. **`alike_v1` median across 48 lives was `8.9`** (47/48 lives at `K=2` and 46/48 at `K=3` scored `~8.9`, 250× better than `sw40`), **BUT mean was `258.7 / 350.4 / 402.3`** because **Life 12 (`K=2,3`) and Life 3 (`K=3`) blew up (`7515–12008`)**!
  - `luck+jumps`: `sw40 2532.6`, `toldA 528.5`; `alike_v1` scored **`783.4 / 799.3 / 797.3`** (`0.31× sw40`, learning `pJ=1.7e-3, pO=2.0e-2`).
- **Trace of Life 3 & Life 12 (`51525`) exposed two exact bugs in `v1`'s `(d_big, r_big)` estimator:**
  1. `jeffreys_posterior(..., x_max=50 / 1e4)` jumped `d_big → 13` and `r_big → 1200` on turn 0 (when `H ~ 1e-4`), blinding `ten_small` (`s_J = 240` vs true `J^2 = 0.09`).
  2. Fisher `1/s_O^2` curvature weighting gave normal turns **100× more weight** whenever `r_big` dipped, causing a positive-feedback collapse `r_big → 1.1` on Lives 3 & 12 (`t=1000`), forcing later outliers onto branch `J` (wiping out memory).
- **`alike_merge_v2.py` fix & pre-registered guesses (before running):** Replace Jeffreys-Newton on `(d_big, r_big)` with exact, bound-free conjugate excess-variance accumulators `d_big = (d_big0 + S_J)/(1 + N_J)`, `r_big = (r_big0 + S_O)/(1 + N_O)` (eliminating `x_max` caps, variance floors, and `1/s^2` collapse). Guesses: (1) `rare_luck` drops from `258/350/402` to **`10–15`** with `0/48` blowups at all `K=2,3,4`; (2) `luck+jumps` drops from `783–799` to **`600–700`**; (3) `ten_small` improves from `298.7` to **`265–285`**; (4) other 6 bodies match/improve `v1`; (5) 10× constant sweep moves all 4 bodies `< 15%` except possibly `d_big0 = 0.1/10` on `one_jump` (`15–25%`).

### 13.3 `alike_merge_v2.py` Results (`51526`–`51529`, `51531`–`51533`, `51545`)

#### All 9 Bodies (`M=20, n=48, T=3000`, `1500-3000`; ALL versions alike, starting from 1 version!)

| Body (`1500-3000`) | `toldA` | `bank` | **`sw40`** (40 mem) | Cast `tang2` / `3v` | **`alike_v2 K=2`** | **`alike_v2 K=3`** | **`alike_v2 K=4`** | Learned (`K=3` median) |
|---|---|---|---|---|---|---|---|---|
| `no_change` | `7.1` | `7.4` | `7.5` | `11.1` / `9.6` | **`9.1`** (`1.21×`) | **`9.1`** | **`9.1`** | `pJ=6.3e-6, pO=3.6e-5, d=2.2e-7` |
| `d=1e-4` | `163.1` | `163.1` | `163.2` | `163.9` / `163.6` | **`163.8`** (`1.00×`) | **`163.8`** | **`163.8`** | `pJ=7.7e-6, pO=3.8e-5, d=1.1e-4` |
| `d=1e-2` | `2986.4` | `2986.4` | `2986.4` | `2991.9` / `2986.7` | **`2989.6`** (`1.00×`) | **`2988.4`** | **`2988.4`** | `pJ=2.8e-5, pO=1.3e-4, d=9.9e-3` |
| **`one_jump`** | `181.5` | `607.5` | `205.5` | `209.5` / `248.8` | **`186.2`** (`0.91×`) | **`185.7`** (`0.90×`) | **`186.3`** (`0.91×`) | `pJ=3.4e-4, pO=3.6e-5, dB=0.73` |
| **`1e-4+jump`** | `315.6` | `593.3` | `342.8` | `343.4` / `380.7` | **`321.3`** (`0.94×`) | **`321.2`** (`0.94×`) | **`320.3`** (`0.93×`) | `pJ=3.4e-4, pO=4.0e-5, d=1.1e-4` |
| **`ten_jumps`** | `800.4` | `1382.5` | `919.7` | `919.3` / `936.1` | **`824.8`** (`0.90×`) | **`820.9`** (`0.89×`) | **`820.8`** (`0.89×`) | `pJ=3.4e-3, pO=5.0e-5, dB=0.84` |
| `ten_small (J=.3)` | `214.3` | `333.6` | `264.4` | `290.5` / `279.6` | `297.0` (`1.12×`) | `292.8` (`1.11×`) | `291.7` (`1.10×`) | `pJ=6.6e-4, dB=0.55, d=2.5e-4` |
| **`rare_luck`** (`2%, σ=10`) | `6.7` | `1653.8` | `2235.9` | — | **`8.6`** (`0.004×`) | **`8.6`** (`0.004×`) | **`8.5`** (`0.004×`) | `pJ=8.5e-6, pO=2.0e-2, rB=110, d=2.2e-7` |
| **`luck+jumps`** (`5J + 2%O`) | `528.5` | `2405.6` | `2532.6` | — | **`588.1`** (`0.23×`) | **`579.6`** (`0.23×`) | **`575.5`** (`0.23×`) | `pJ=1.7e-3, pO=1.9e-2, dB=1.1, rB=102` |

- **Verdict vs cast & `sw40`:** Alike versions with Astra's log-det merge price and symmetric rare-change / rare-luck laws **beat** our hand-cast (`tang2` and `3v`) on 8/9 bodies (`one_jump` drops `209.5 → 185.7`, only `+4.2` above `toldA`; `1e-4+jump` `343.4 → 320.3`, `+4.7` above `toldA`; `ten_jumps` `919.3 → 820.8`, `+20` above `toldA`; `no_change` `11.1/9.6 → 9.1`), and crush `sw40` by **`260×`** on `rare_luck` (`8.5` vs `2235.9`, `0/48` blowups) and **`4.4×`** on `luck+jumps` (`575.5` vs `2532.6`). Even **`K = 2` alike versions** suffices (`<= 1.5%` gap to `K = 4` across all 9 bodies).
- **Where it loses & why:** (1) `ten_small (J=0.3)`: `291.7` vs `sw40 264.4` (`+10%`, and `+12` vs `3v 279.6`). With only one rare-jump scale `d_big` born at `1.0`, a small jump (`J^2 = 0.09`, `e^2 ~ 2.8`) gets tiny turn-1 weight and merges away before turns 2..10 confirm it or pull `d_big` down. (2) `no_change`: `9.1` vs `sw40 7.5` (`+1.6`, from the direct-$d$ Jeffreys tail on `[0, inf)`, not merging).

#### Remaining Constants & 10× Sensitivity (`K=3`, `n=48`, `1500-3000 [0-300]`)
Remaining constants: budget `K ∈ {2,3,4}`, `d0_birth = 1e-3`, `d_max = 2.0`, `Q = 5`, `p0_birth = 1e-2` (prior weight `1` turn), `p_max = 0.45`, `d_big0 = 1.0`, `r_big0 = 100.0` (prior weight `1` event; no caps or floors on `d_big, r_big`).

| Perturbation (`K=3`) | `no_change` | `one_jump` | `rare_luck` | `luck+jumps` | Max `1500-3000` shift |
|---|---|---|---|---|---|
| `BASE` | `9.1 [181]` | `185.7 [181]` | `8.6 [209]` | `579.6 [209]` | — |
| `d0_birth = 1e-4 / 1e-2` | `9.1 / 9.1` | `185.7 / 185.7` | `8.6 / 8.6` | `579.6 / 579.9` | **`0.05%`** |
| `p0_birth = 1e-3 / 1e-1` | `9.1 / 9.1` | `186.0 / 197.3` | `8.5 / 8.7` | `580.4 / 596.3` | **`+6.2%` (escapes `p0=0.1` trap!)** |
| `d_big0 = 0.1 / 10` | `9.1 / 9.1` | **`290.1` / `201.3`** | `8.7 / 8.6` | **`771.8` / `759.6`** | **`+56%` / `+33%` (REAL)** |
| `r_big0 = 10 / 1000` | `9.0 / 9.1` | `186.4 / 185.6` | **`60.8`** / `8.7` | **`746.4`** / `585.8` | **`7×` on `rare_luck` (still `37× < sw40`), `+29%` on `luck+jumps`; `1.1%` at `1000`** |
| `p_max = 0.15` | `9.1 [181]` | `185.7 [181]` | `8.6 [209]` | `579.6 [209]` | **`0.0%`** |
| `Q = 1` | `9.5 [184]` | `186.0 [184]` | `9.0 [216]` | `579.6 [216]` | **`+4.6%`** |

- **Honest sensitivity finding:** `d0_birth`, `p0_birth` (including `p0=0.1`), `r_big0=1000`, `p_max`, `Q`, and `K` are essentially flat (`0–6%`). The **only** real sensitivity is the birth scales `(d_big0, r_big0)` when shifted 10× too small (`d_big0=0.1` hurts `one_jump +56%` because only 1 jump ever occurs; `r_big0=10` hurts `rare_luck` `8.6 → 60.8` because early outliers `e^2 ~ 100` prefer `s_J = 21` over `s_O = 11` before `r_big` adapts up) or `d_big0 = 10` (`+31%` on `luck+jumps` because `s_J = 200` steals early outliers). Before rare events occur, only `(d_big0, r_big0)` sets the turn-1 likelihood split between rare change and rare luck.

---

## 14. Unknown Rare-Event Size, Shared-Slot Alike on HalfCheetah, and Clock-Broken Shuffle (`10513ec5`)

### 14.1 Pre-registered Guesses (Written Before Launching Any Run)
1. **Item 1 — Unknown rare-event size (`alike_unknown_size_v1.py`, continuous learnt log-normal laws $\log q_t \sim \mathcal{N}(\mu_J, \sigma_J^2)$, $\log r_t \sim \mathcal{N}(\mu_O, \sigma_O^2)$ with birth $\sigma_0 = \log 10$, exact marginal likelihood + exact posterior-averaged $(m, C)$ over this row's size, NO menu of sizes):**
   - **What remains unidentifiable before the first rare row (honest, no fix):** On turn 1 of the first big miss, a jump of size $q = r/\|x_t\|^2$ and an outlier of size $r$ give the identical scalar predictive variance $s_0 + r$, so ONLY the birth prior density ratio splits them on turn 1 (later rows $t+1,\dots$ separate them). On `one_jump` (only one jump ever), no earlier jump exists to narrow $\sigma_J$, so we pay an irreducible O(1)-bit scale-uncertainty price.
   - **Guesses (`K=3`, `1500-3000`):** `ten_small (J=0.3)` drops from `292.8` to **`260–278`** (`0.98–1.05× sw40 264.4`); `one_jump` at `d_big0 = 0.1` drops from `290.1` to **`190–215`** (`d_big0 = 10` stays `190–210`); `rare_luck` at `r_big0 = 10` drops from `60.8` to **`10–18`** (`100/1000` stay `9–11`); slight risk of `no_change` edging up `9.1 → 9.5–11` from low-tail mass.
2. **Item 2 — Shared-slot alike versions on HalfCheetah (`r=18` and `r=64`, births `100/1/1e-4`, per-life mean ± SE, + ms/row vs net fwd+bwd):**
   - **Guesses:** Rare luck WILL take HalfCheetah's foot contacts (curing `K=2`'s `.133–.156` blowup and `3v`'s `r=64, l0=1e-4` `.112` failure!), beating `K=1` on `r=64 l0=1` slightly or tying (`.095–.098 / .062–.066`), AND improving `r=64 l0=100` in the 1st half (`.217 → ~.12–.16`), though birth `100` may still lag birth `1` slightly in the first ~200 rows before `l` settles. Memory cost per row: `~2–4×` network forward+backward at `r=18`, `~5–10×` at `r=64` (CPU/GPU timed explicitly).
3. **Item 3 — Clock-broken shuffle control + list of remaining hand-set pieces in `whole_agent_v3.py`:**
   - **Guess:** Permuting `u` across BOTH lives and turns (breaking the `+d` idle clock) will drop `h_u_scram` on `NARROW_LAND` from `+23%` (`54/100` awake) straight to **`0%`** (`0/100` awake, matching `u_iid`).

### 14.2 Pre-registered Guesses for HalfCheetah Refutation (`82a15bfe`, `hc_diag_v1.py`, Written Before Launching)
1. **Control (`k1`, `r=64, l0=1`, both rare off):** Will reproduce `K=1`'s exact `.0969±.0020 / .0660±.0024` (`NLL -22.07`), proving the MSE gap is NOT an implementation bug or Astra's merge-price mismatch.
2. **2-arm isolation (`j_only` vs `o_only`, `K=2, r=64, l0=1`):** `o_only` (rare luck ONLY) causes `> 80%` of the `.0660 → .0851` MSE degradation while delivering the `-22.07 → -22.68` NLL win (`pO ~ 0.18–0.20`), because it downweights systematic foot-contact nonlinearities; `j_only` (rare change ONLY) will blow up on foot contacts (just like `hc_switch_v1 K=2` in `51456`!) or degrade both MSE and NLL.
3. **Step 3 learnability test on rows booked as luck (`w_O > 0.5`):** At the next similar row (`dt ∈ [5, 200]` and `[20, 200]`), rows booked as luck will show strong same-sign residual persistence (`65–80%` dominant-head same-sign vs `50%` unrelated, `cos(e_t, e_{t'}) ~ +0.3 to +0.6`), directly **confirming** lead's guess that HalfCheetah's booked-as-luck rows are mostly learnable state-dependent nonlinearities.
4. **Speed:** Sparse incremental merging (Cholesky only on non-tiny active pairs, updating only `bi`) will cut `hc_alike`'s `69–97 ms/step` down to `~10–25 ms/step` (`~30–60s` per full 16-life job).

### 14.3 Drift-Correction Audit, Attribution, and Clean Averaged-Forecast Model (`alike_clean_v1.py`, `51567`–`51587`)
- **Limit binding audit after row 100 (`51567`, out of `48 × 2900 = 139,200` life-rows):**
  - `p_max = 0.45`: **`0`** on `no_change`, `one_jump`, `ten_small`, `rare_luck` (deleted & replaced by exact 3-outcome simplex `(A_0, A_J, A_O)`; `drop_diff = 0.00e+00`). **HOWEVER, bound hard (`p_O = 0.45`) on HalfCheetah `r=64 l0=100` (`51563`)!**
  - `dlt_5 = 5.0` (tangent clip) and `var_04 = 0.04` (log-size variance floor): **`0`** on all 4 bodies (`drop_diff = 0.00e+00`; both deleted).
  - `step_2 = ±2.0` (Newton step clip): **bound `16 / 40 / 16 / 1544` times** (`no_change / one_jump / ten_small / rare_luck`), confirming it was patching a missing exact Bayes update over $\delta = \log q - \mu_q \sim \mathcal{N}(0, \sigma_q^2)$.
- **2×2 Attribution on `ten_small` (`J = 0.3`, `toldA = 214.3`, `sw40 = 264.4`, `51568`–`51577`):**
  - `attrA` (`E[q]` alone, no `Q_jmp`): `BASE 298.6`, `dB=0.1: 245.1`, `dB=10: 298.9`
  - `attrB` (`exp(E[log q])` alone, no `Q_jmp`): `BASE 240.5`, `dB=0.1: 241.0`, **`dB=10: 297.4`** (fails at `dB=10`!)
  - `attrC` (`E[q]` + `Q_jmp`): `BASE 273.1`, `dB=0.1: 241.0`, `dB=10: 298.8`
  - `attrD` (`exp(E[log q])` + `Q_jmp`, Pass 2): `BASE 240.0`, `dB=0.1: 239.3`, **`dB=10: 263.1`** (`Q_jmp` rescues `dB=10` by `-34.3`!)
  - **`attrE` (`run_alike_clean`: unknown $\delta \sim \mathcal{N}(0, \sigma_q^2)$ IN belief, exact averaged forecast & Bayes update, exact 3-outcome simplex, ZERO hand caps/floors/clips, ZERO plug-in size):** **`BASE 238.1`, `dB=0.1: 239.6`, `dB=10 (111× off!): 246.6`** (genuinely beats `sw40 264.4` at all three!).
- **Complete 9-body benchmark of `CLEAN` (`attrE`, `51578`–`51585`, `K=3, n=48, 1500-3000`) vs `373` (`alike_v2`) & `sw40`:**

| Body | `toldA` | `sw40` | `373` (`alike_v2`) | **`CLEAN` (`attrE`)** | Δ vs `373` | Post-jump NLL (`avg / lm / eq`, rows `t_J+1..t_J+20`) |
|---|---|---|---|---|---|---|
| `no_change` | `7.1` | `7.5` | `9.1` | **`9.5`** (`1.27×`) | worse `+0.4` | — |
| `d=1e-4` | `163.1` | `163.2` | `163.8` | **`163.6`** (`1.00×`) | better `-0.2` | — |
| `d=1e-2` | `2986.4` | `2986.4` | `2988.4` | **`2988.4`** (`1.00×`) | tie `0.0` | — |
| `one_jump` | `181.5` | `205.5` | `185.7` | **`186.8`** (`0.91×`) | worse `+1.1` | `2.321 / 2.393 / 2.301` (`lm` worse `+0.072`) |
| `1e-4+jump` | `315.6` | `342.8` | `321.2` | **`322.8`** (`0.94×`) | worse `+1.6` | `2.297 / 2.391 / 2.294` (`lm` worse `+0.094`) |
| `ten_jumps` | `800.4` | `919.7` | `820.9` | **`826.7`** (`0.90×`) | worse `+5.8` | `2.050 / 2.141 / 2.042` (`lm` worse `+0.091`) |
| **`ten_small`** | `214.3` | `264.4` | `292.8` | **`238.1`** (`0.90×`) | **win `-54.7`** | `1.100 / 1.100 / 1.097` |
| `rare_luck` | `6.7` | `2235.9` | `8.6` | **`9.2`** (`0.004×`) | worse `+0.6` | — |
| `luck+jumps` | `528.5` | `2532.6` | `579.6` | **`602.2`** (`0.24×`) | worse `+22.6` | `2.283 / 2.407 / 2.295` (`lm` worse `+0.124`) |

- **`sig0_log` sensitivity (`51587`, `log 3 / log 10 / log 30`):** `no_change: 9.5/9.5/9.5`, `one_jump: 186.7/186.8/186.9`, `ten_small: 258.8/238.1/241.2`, `rare_luck: 9.0/9.2/9.4`.
- **Post-jump NLL finding:** On all 4 large-jump bodies, `exp(E[log q])` plug-in (`lm`) is worse than the exact averaged forecast (`avg`) by **`+0.072` to `+0.124` nats/turn**.

### 14.4 HalfCheetah Results & Refutation Protocol (`hc_alike_v1.py`, `hc_diag_v1.py`, `51559`–`51565`, `51596`, `51600`, `51613`–`51615`)
- **Bench (`51559`, CUDA synchronized, `16` lives, `H=64, P=3120, G=18`):** `net_fwd+bwd = 0.330 ms/step (0.0206 ms/row)`, `full_G18_Jacobian = 0.082 ms/step (0.0051 ms/row)`.
- **Synchronized GPU profile (`51596`, `K=2, r=64, 16 lives`):** `TOTAL = 98.5 ms/step (6.15 ms/row, 298× net_fwd+bwd)` — `merge = 55.6 ms (56.5%)`, `branches = 26.4 ms (26.8%)`, `eigh = 6.6 ms (6.7%)`, `proj = 5.8 ms (5.9%)`, `fj = 2.4 ms (2.5%)` (FP64 cuSOLVER small-matrix Choleskies + `torch.nonzero` GPU→CPU syncs).
- **`hc_alike_v1.py` full 6-cell sweep (`51560`–`51565`, `K=2`, `E=16`, scored at `f(sum w m)`):**
  - `r=18`: `l0=100`: `.1475±.0033 / .1066±.0028` (`NLL -19.18`, `pO=.32`); `l0=1`: `.1288±.0028 / .0911±.0027` (`-20.97` v `K=1`'s `-20.18`, `pO=.16`); `l0=1e-4`: `.1258±.0030 / .0898±.0031` (`-21.00`, `pO=.16`).
  - `r=64`: `l0=100`: `.2307±.0164 / .1308±.0071` (`-19.05`, **`pO=.45` hit `p_max` cap!**); `l0=1`: `.1101±.0033 / .0851±.0026` (**`NLL -22.68`** v `K=1`'s `-22.07`, beats Adam `.143/.087`, loses to `K=1` MSE `.0969/.0660`); `l0=1e-4`: `.1102±.0032 / .0851±.0021` (**`NLL -22.74`**, identical to `l0=1`, curing `3v` cast's `.1116` failure).
  - Astra's 3 code-review catches (`ee116296`, `363aa53f`, all conceded & fixed in `hc_diag_v1.py`): (1) merge ranking used independent rank-1 `dm_til`/`dm_perp` instead of exact written-cov `logdet(V_til) + K_rem*log(vbg + al(1-al)dm_perp2/K_rem)`; (2) `v_sl <= v_bg` clamp & `C_bar` eigenvectors are approximations, not exact constrained KL; (3) `hc_alike_v1` scored `f(sum w m)` rather than `sum w f(m)` and printed final `p_O` instead of `N_O/T`.
- **Refutation protocol (`hc_diag_v1.py`, `r=64, l0=1`, zero hand caps/floors/clips, Astra written-cov logdet, all 3 reads `avgW / mixF / topK`):**
  1. **Step 1 control (`k1`, `51600`, `E=16`):** `1st = 0.0966±.0024 / 2nd = 0.0666±.0024`, `NLL = -18.83 / -21.96` (`E=8` subset: `0.0962±.0034 / 0.0700±.0041`, `-18.82 / -21.54`, `16.8 ms/step = 1.05 ms/row`). Reproduces `K=1` cleanly — gap is NOT implementation.
  2. **Step 2 isolation (`E=8`):**
     - `j_only` (`51613`): blows up on BOTH MSE and NLL (`1st 0.1819 / 2nd 0.2003`, `avgW=mixF=0.2003, topK=0.2006`, `NLL -10.41`, `fJ = N_J/T = 0.034`, `lB = 54`, `distF = 0.021/0.016, relJ = 0.012/0.011`).
     - `o_only` (`51614`): reproduces the ENTIRE MSE-vs-NLL split (`1st 0.1042±.0045 / 2nd 0.0851±.0077`, **`avgW = mixF = topK = 0.0851` to 4 digits!**, **`NLL = -20.54 / -24.26`**, `-2.72` nats/turn better than `k1`; actual posterior allocation **`N_O/T = 0.262`**, `30.2%` of 2nd-half rows have `w_O > 0.5`; `distF = 0.010/0.006, relJ = 0.008/0.006`). Neither weight averaging nor Jacobian averaging causes the MSE gap.
     - `both` (`51615`): `1st 0.1084±.0039 / 2nd 0.0870±.0038` (`avgW=mixF=0.0870, topK=0.0872`, `NLL = -19.61 / -22.42`, `distF = 0.044/0.044`, `relJ = 0.005/0.007`, `wMin = 0.040/0.053`, actual allocation `fJ = N_J/T = 0.011`, **`fO = N_O/T = 0.181`**, `19.8%` of 2nd-half rows with `w_O > 0.5`).
  3. **Step 3 learnability test on rows booked as luck (`51614`, `51615`, `22,400` 2nd-half rows) — CONFIRMS lead's guess:**
     - `o_only` (`6,763` [`30.2%`] with `w_O > 0.5`): `next_sim [+5..+200]` `LUCK` (`cosX=.886`) has `same_sign(dom=60.2%, all18=57.1%, pay=60.1%)`, **`cos(e_t, e_{t'}) = +0.215`** vs `NORM` (`57.6%/53.7%/53.4%`, **`+0.104`**); `next_sim [+20..+200]` (full stride later!) `LUCK` has `59.4%/56.5%/59.6%`, **`+0.199`** vs `NORM` **`+0.101`** vs `unrelated [+100]` (`51.6%/50.3%/50.2%`, **`+0.011`**).
     - `both` (`4,427` [`19.8%`] with `w_O > 0.5`): `next_sim [+20..+200]` `LUCK` (`cosX=.886`) has `same_sign(dom=56.1%, all18=54.2%, pay=55.8%)`, **`cos(e_t, e_{t'}) = +0.128`** vs `NORM` (`54.5%/52.1%/51.9%`, **`+0.057`**) vs `unrelated [+100]` (`50.1%/50.1%/50.0%`, **`+0.003`**).
     - Rows booked as luck have **>2× stronger repeatable residual correlation** than normal rows even a full stride later!
- **Law separating "I am wrong here" from "this row was odd" (no cap, no threshold):** Offer a third, **local** explanation alongside transient luck (`O`, `+r I_G`, weights frozen) and global jump (`J`, `+q I_P`, all weights loosened): **local weight bump (`L`, `+q J_t' (J_t J_t')^{-1} J_t` in the `G`-dim Jacobian subspace of row $t$)**. On row $t$, `L` updates weights along `J_t'` WITHOUT loosening the `P - G` orthogonal weights; on later rows $t'$, `L` beats `O` when similar states (`J_{t'} J_t' != 0`) repeat the same-sign miss, `O` beats `L` when similar states do not repeat (true odd luck), and `J` beats `L` only when unrelated states (`J_{t'} J_t' ≈ 0`) also miss!

### 14.5 Item 3 — Clock-Broken Shuffle (`scram_diag_v2.py`, `51555`) & Remaining Hand-Set Pieces in `whole_agent_v3.py`
- **Clock-broken shuffle (`51555`, per-life random time permutation of another life's `u`, breaking the `+d` idle clock):**
  - `NARROW_LAND r=2`: `h_u .6756 (+89%)`, `old_scram .4535 (+23%, sub=.14)` → **`clk_broken .3885±.0043` (`+4.0%`, `sub=.00`, `18/100` awake — 83% of fake gain vanishes!)**.
  - `NARROW_LAND r=0`: `old_scram .4536 (+24%)` → **`clk_broken .3823±.0031` (`+2.2%`, `sub=.00`, `14/100`)**.
  - `NARROW_FRESH r=2`: `old_scram .4441 (+20%)` → **`clk_broken .3892±.0040` (`+4.2%`, `sub=.00`, `21/100`)**.
  - `ANISO`: `h_cov .3724 (+51%)`, `h_u .3100 (+25%)`, `old_scram .2742 (+10%)` → **`clk_broken .2698±.0055` (`+8%`, `sub=.00`)**.
- **Hand-set pieces still left in `whole_agent_v3.py` (which already has zero policy/actor weights — act is `argmax_a [rhat_a + dh_a]`):**
  1. Belief summary features `f(s)` (`[k, mx, u]` or `[k, x, mx, C_tri, u]`) and linear/piecewise-linear form of `h`.
  2. Shared belief-landing grouping (`picked ∈ {0, 1}` across arms) and predictors `z_a = [1, (x), b_a]`.
  3. Unit ridge priors `I` on normal equations (`A_h, X_sh, A_q, G_ff`), `t < 2` warm-start, and periodic solve schedule (`t < 150` or `% 10`).
  4. `seen_safe` shortcut knowing arm 0 has zero-noise pay `k_cur`.
  5. Older `354` memory birth/clip constants (`psi_0=0`, `±30`, `I_2`, `0.25` damping) — replaceable by `alike_clean`.
  6. Deterministic lowest-index tie-break (`NOSTART` stays `0%` without first variation).

---

## 15. Design, Cost & Self-Critique: First Acting One-Life HalfCheetah Agent (`3a1e5d56`, `284d164c` — No Run Yet)

### 15.1 One-Page Design (Revised After Self-Critique; `K=1` Belief + `(131)` Worth, Updating Every Row)

1. **Kept state $s_t = (o_t, \kappa_t) \in \mathbb{R}^{18}$:**
   - Physical observation $o_t \in \mathbb{R}^{17}$ plus **1 hand-picked belief summary scalar $\kappa_t$** (Astra is on learning it; global sharpness $\log(v_{\text{bg}}/\bar{v}_{\text{sl}})$ was cut after self-critique flagged it as an uncontrollable age clock per item 45):
     $$\kappa_t = \log\!\left(1 + \frac{1}{18}\operatorname{tr}\big(J(m_t; o_t, a=0)\, C_t\, J(m_t; o_t, a=0)'\big)\right).$$
   - Changes every row from both $o_t \to o_{t+1}$ and $C_t \to C_{t+1}$; still explicitly hand-picked, blind to nonzero-torque doubt (50) and covariance alignment (53).

2. **Facts (ONE shared `K=1` network, NO rare explanations):**
   - Exact `K=1` direct-$l$ memory (`direct_l_scales_v2.py` / `hc_diag_v1.py k1`: `H = 64` tanh MLP with linear skip, `r = 18` slots [or `64`], per-head base noise `v_obs`, `Q = 5` averaged precision, zero caps/bonuses/noise).
   - **Shared across beliefs (379):** Physical targets $(\Delta o_t \in \mathbb{R}^{17}, r_t \in \mathbb{R})$ read ONLY $(o_t, a_t, 1)$ (`D = 24`); summary landing $\Delta\kappa_t \in \mathbb{R}$ shares hidden units $h(o_t, a_t)$ plus a linear skip on $\kappa_t$ (`G = 19`, `P = 19·24 + 64·24 + 19·64 + 1 = 3,209` weights under one $A_t = a_t I + B_t' B_t$).
   - On 1,000-step truncation resets (`t = 999 → 1000`), update only the pay head on the fact net; include the reset transition in `(131)` so the continuing life recurs through the start law $\nu$ ($\lambda = 1/1000$).

3. **Worth — `(131)` average-pay solve on actual rows & actual acts, NO discount:**
   - Linear in fixed stationary features $\phi(s) \in \mathbb{R}^{128}$: `arcsinh(o)` (17; linear near 0 for pitch/height, log-scaled for large velocities — replaces `o/10` after self-critique), `κ_t` (1), and `110` fixed unit-Gaussian random `tanh(W_rf [arcsinh(o), κ] + b_rf)` features.
   - Exact accumulating `(131)` LSTD: $M_t = \lambda_0 \operatorname{diag}(0, I_{128}) + \sum_{i<t} [1, \phi_i]'[1, \phi_i - \phi_{i+1}]$, $b_t = \sum_{i<t} r_i [1, \phi_i]'$, $[\hat\rho_t, w_t]' = M_t^{-1} b_t$ (unpenalized intercept $\implies$ bit-exact pay-shift invariance).
   - Solved directly via `np.linalg.solve` (with `lstsq` fallback if singular; Sherman-Morrison dropped after self-critique flagged blowup on nonsymmetric $M_t$) every row for `t < 200` and every 10 rows thereafter (`~0.015 ms/row` amortized).

4. **Act — 1-step max under pay + worth of mean landing, NO noise/bonuses/caps:**
   - $a_t = \arg\max_{a \in [-1,1]^6} F_t(a)$ with $F_t(a) = \hat r(o_t, a) + w_t' \phi(o_t + \widehat{\Delta o}(o_t, a),\, \kappa_t + \widehat{\Delta\kappa}(o_t, \kappa_t, a))$.
   - **Optimization:** 14 deterministic starts (`0`, `a_{t-1}`, `±e_1..±e_6`) × 10 batched steps of projected gradient ascent (Barzilai-Borwein + backtracking) on `[-1, 1]^6`.
   - **Where the model has never been & `379` lock (`worth_on_belief_v2.py`: 14/400 unforced lives lock at unknown, mean 361 v myopic 283):**
     - *OOD exploitation:* early `w_t` and linear-skip extrapolation slam $a_t$ into extreme box corners (`{-1,+1}^6`), risking delusion surfing or flipping onto its back.
     - *How a `379` lock shows on HalfCheetah (note: overclaim and `L_err` BOTH vanish in a lock, item 21!):* (i) **lived vs untested doubt gap** — lived `u_lived = tr(J(o_t, a_t) C_t J')` collapses while box doubt `u_box = mean_{±e_i} tr(J(o_t, a) C_t J')` at the *same* lived postures stays `> 5–10×` larger (item 50); (ii) **act/posture collapse** — episode `std(a_t) < 0.1` or inverted pitch `|o_1| > 1.5` for `> 80%` of turns with flat/negative pay; (iii) **delusion surfing** shows early (rows 2k–5k) as persistent positive overclaim $F_t(a_t) - (r_t + h_t(s_{t+1})) \gg 0$ and `|a_j| > .99` corner saturation `> 80%`. Detecting probabilistic locks (like `14/400`) requires multi-seed reporting (median, mean, worst life), not seed 1 alone.

5. **Corrected cost per row for ONE life (`E = 1`, single-threaded CPU BLAS/LAPACK):**
   - Previous `7–14 ms/row` (`hc_diag_v1 K=2`) was FP64 GPU cuSOLVER Cholesky/sync overhead (`merge 56.5%`, `branches 26.8%`); GPU `K=1` was `16.8 ms/step`.
   - **Exact single-life CPU cost** (audited by adversary — initial estimate was 2–3× too low due to missing 2× MAC factor, `Q_perp`, `Gp`, `J_0 U'`, and 14×10 act-search dispatch):
     - **`r = 18` (`r+G = 37`, `~16.5M` FLOPs GEMM):** `K=1` projections/rotation `~0.9–1.2 ms` (or `~0.5–0.7 ms` in FP32 GEMM) + LAPACK `eigh(37)/chol(19)` `0.12 ms` + act search `0.35–0.6 ms` + env `0.05 ms` + `(131)` `0.02 ms` $\implies$ **`~1.5–2.0 ms/row`** (`~1.0–1.3 ms/row` with FP32 basis GEMMs) $\implies$ **2-minute run reaches `~60k–100k` rows** (`60–100` episodes).
     - **`r = 64` (`r+G = 83`, `~65M` FLOPs GEMM):** basis rotation `Q_top' U_til` (`35M` FLOPs) + projections dominate (`~3.5–4.5 ms`) + `eigh(83)` `0.3 ms` + rest `0.6 ms` $\implies$ **`~4.5–5.5 ms/row`** $\implies$ **2-minute run reaches `~22k–26k` rows**.
     - *Dominant cost:* `r × P` basis projections/rotations (`~60–75%`) and 14×10 act search (`~20–25%`).

6. **Baselines & tightened drop criteria (before any run):**
   - **Baselines at equal rows (`100k` at `r=18` / `50k` at `r=64`, all rows counted):** random `U([-1,1]^6)` (`~ -280/ep`); own ablations myopic (`h_t ≡ 0`) and `o`-only `(131)`; item `34` single-life baselines: `natural_v2/v5` median **`184k` at 50k / `474k` at 100k (`6,060/ep` late)**, repo `TD7` **`110k` at 50k / `603k–618k` at 100k (`11,000–11,500/ep` late)**.
   - **Drop the design (no tuning!) if:** (a) last-10-ep mean return **`< +1,500 / ep`** (`< 25%` of `natural_v5`, tightened from `+500` after self-critique caught crippled-lock pass) OR fails to beat myopic `h_t ≡ 0` by `> +200 / ep`; OR (b) overclaim stays `> 50%` of `|h_t|` span or `L_err/L0_err > 0.50` past row 10k; OR (c) drop hand-picked `κ_t` if `(o, κ)` loses to `o`-only `(131)` by `> 15%`.

### 15.2 Adversarial Self-Critique (Unresolved Flaws Left Open Before Running)
An independent `Design Adversary` subagent (`b4b584eb`) attacked §15.1. Fixes adopted above: cut clock `κ_{t,1}`, replaced `o/10` with `arcsinh(o)`, cut Sherman-Morrison, corrected `2–3×` FLOP undercount, tightened drop bar to `+1,500/ep`, added `u_box/u_lived` lock detection. **Five serious flaws remain UNRESOLVED by design:**
1. **Mean-landing greedy max erases learning value (items 49, 57):** Evaluating `φ` at the mean landing drops `½ V_mm` and `½ KCK':V_xx + KC:V_xθ`, leaving only first-order `∂h/∂κ · Δκ̂` (whose sign is arbitrary in general).
2. **`(131)` loses its proof guarantees in continuous 19-D:** Non-tabular LSTD has no `G_t ≥ 0` monotonicity; unweighted `∑_{i<t}` permanently mixes early bad flailing/back-crawl rows into `w_t` (26); periodic reset every 1,000 steps violates `P_{sa} ≥ 2λν` and amplifies LSTD bias `~1000×`; 110 random `tanh` features smear contact/flip cliffs.
3. **Hand-picked `κ_t` is still blind and leaks into physics:** `J_0` at `a=0` ignores nonzero-torque uncertainty (50) and covariance alignment (53); a linear skip on `κ_t` cannot fit `ΔL = -L²/(σ²+L)`; sharing `W_1` and `A_t` with `Δκ` injects nonstationary `κ` drift into physical slots.
4. **Remaining hand-set dials:** `λ_0`, `W_rf, b_rf`, 14 starts (`±e_i` misses coupled multi-joint corners), and `K=1` births (`l_0, w1_init, v_obs, r, Q`).
5. **Zero-noise exposure failure (378, 379):** Without forced offers or variation, `378`'s `αt` exposure premise fails; back-crawl or timid-gait locks will happen on a fraction of lives that seed 1 alone cannot measure.






















---

## 16. First Acting HalfCheetah-v4 Run: Past Acts vs Present Way vs Myopic (`afd45ef7`, `a22e40c1`)

### 16.1 Pre-Run Checks (`51673`, `51674`) & Pre-Registered Guesses (Before Launching Main Run)

**Pre-run verification (`hc_act_v1.py`, CUDA ROCm, `r=18, H=64, l0=1.0`, `8` lives/arm):**
1. **Mixed-precision `K=1` parity on saved HalfCheetah rows (`51673`, `r=18, E=8, T=6000`):** `1st = 0.1153 ± 0.0034`, `2nd = 0.0817 ± 0.0046`, `l_end = 1.8e-4` (matches FP64 `r=18` reference `0.1164 / 0.0792` within 1 SE; `762 MB` VRAM).
2. **Fact-net input scaling on raw HalfCheetah-v4 (`51673`, 2,000 lived smooth-rollout rows):** `arcsinh(o)` gets `L_err/L0_err = 0.2322` (`pay = 0.2948`) vs raw `o`'s `0.3904` (`pay = 0.4755`, `1.68×` worse due to velocities `~20` saturating `tanh(W_1 x)`). Using stationary `arcsinh(o)` (labeled placeholder).
3. **Act-solver check vs heavy `256×50` reference on 200 lived raw HalfCheetah states (`51673`):**
   - `past_acts` (`mean(F* - F(0)) = 1.4161`): `32×15` misses `0.00373 (0.26%)`; **`14×10` misses `0.03611 (2.55%, p95 0.189)`** (`3.29 ms/step`); `8×10` misses `3.92%`; `14×5` misses `6.89%`. Chosen: **`14×10`**.
   - `present_way` `Q(o, a)` (`mean(Q* - Q(0)) = 0.6299`): `14×10` misses `0.00018 (0.03%)`; `14×5` misses `0.00028 (0.04%)`; **`8×5` misses `0.00169 (0.27%, p95 0.0062)`**; `4×5` misses `0.53%`. Chosen: **`8×5`** (fewer starts/steps verified sufficient!).
4. **`present_way` re-reading & staleness audit on 2,000 fixed lived rows (`51673`, `d_psi = 128` and `256`):**
   - **Pure running sums (`m = 0`, zero re-reading, zero stored rows, `mean age = 1,000`):** **BLOWS UP** — `d_psi = 128`: `res stale/fresh = 6.005 / 6.521`, `res_1k = 5.981` (`11.57× std(r)`), `||w|| = 121.6`, `da = 2.201`; `d_psi = 256`: `res stale/fresh = 15.930 / 23.575` (`44.90× std(r)`), `||w|| = 303.7`, `da = 2.681`. Stale early actions make `M = A - B` near-singular.
   - **Round-robin exact rank-`m` re-reading (`m = 32` or `64` rows/step over all stored rows, `mean age = 16–31`):** **closes stale/fresh gap to `0.001`** (`d_psi = 128`: `res_all = 0.797 / 0.796`, `res_1k = 0.757 / 0.757` [`1.48× std(r)`, matching `past_acts`'s `1.44×`], `||w|| = 9.6`, `da = 0.208–0.269`; `d_psi = 256` gives `0.798 / 0.770`, no gain over `128`).
   - **Bounded 500-row FIFO window (`buf500_m32`, `mean age = 8`):** `res = 0.366 / 0.363` (`0.73× std(r)`), `||w|| = 2.5` (lower residual only because 500 rows are fit with 128 parameters while discarding older rows; higher action drift `da = 0.849`).
   - **Honest verdict on memory:** `present_way` **cannot** run on pure `O(d^2)` running sums (`m = 0` blows up); the cheapest honest version keeps compact lived rows `(o, a, r, o', a_stored)` (`188 bytes/row`) and re-reads `m = 64` rows/step round-robin via exact rank-`m` swaps into `B_t` (staleness `mean ≈ t/128`, `max ≈ t/64`; doubling `m` from `32 → 64` added `0.0 ms/step` on GPU!). Because it still stores all lived rows, it is NOT yet the small-memory rule we are after.

**Pre-registered guesses for the main 4-arm × 8-life acting run (`20,000` rows/life, `solve_every = 1`, `q_refresh = 64`, NO noise/bonus/cap):**
1. **Which attack bites FIRST:** **OOD overclaim + corner pinning (`|a_j| > 0.99`)** bites FIRST (by rows 1k–3k) on BOTH `past_acts` and `present_way` (and `o_kappa`), because maximizing `r_hat + h` or `q(o, a)` over `[-1, 1]^6` with zero uncertainty pullback slams actions into box corners (`bnd > 65–85%`, `over > 0`, `err_far > 1.5× err_near`). Second to bite: **off-policy LSTD instability / large `||w||` spikes** on `present_way` (`M = A - B` losing diagonal dominance when `a*(o')` diverges from lived `a`) AND **placeholder-feature residual** (`res_1k > 0.8× std(r)`) + **zero-noise locks** on a subset of lives (`min` life `< 0`, `u_box / u_lived > 5×`).
2. **Arm-by-arm final return guesses at row `20,000` (mean across 8 lives; drop bar `+1,500/ep`):**
   - **`myopic` (`h = 0`, MAIN):** **`+200 to +900 / ep`** (corners dominate early from linear skip, then `K=1` learns concave `-0.1 ||a||^2` control cost and short-term forward velocity; low spread across lives, low overclaim, no multi-step gait).
   - **`past_acts` (`o_only`, MAIN):** **`+400 to +1,300 / ep`** mean (below `+1,500/ep` drop bar, ahead of `myopic` on median lives; persistent `over > 0`, `bnd > 65%`, `1–3/8` lives locked on back/timid gait at `< 0`, `res_1k / std(r) > 0.8`).
   - **`present_way` (`Q(o, a)` on lived landings, MAIN):** Either **off-policy LSTD blowup / wild OOD overclaim** (`||w|| > 50–500`, `bnd > 85%`, **`-500 to +600 / ep`**, WORSE than `past_acts`!), OR if `lambda0 = 1` stabilizes `M_t`, beats `past_acts` on `min` life by avoiding past-act locks while still capping under `+1,500 / ep`. Primary bet: **off-policy OOD bootstrapping hurts `present_way` (`< past_acts`, high `over` and `||w||` spikes, `-400 to +700 / ep`)**, showing that `380`'s `now` cure needs uncertainty pullback in continuous action spaces!
   - **`o_kappa` (HAND-PICKED):** Ties or slightly trails `past_acts` (`-200 to +100 / ep` vs `past_acts`, **`+300 to +1,200 / ep`**), since `kappa_t` decays monotonically in one life and adds nonstationary drift to `W_1 / A_t`.

### 16.2 Main Run (`51680`, Cancelled at Row 5,000) & Diagnostic Audit (`51706`, `51713`)

**Main run (`51680`, 4 arms × 8 lives = 32 envs, `52–54 ms/step`, stopped at row 5,000 as all arms collapsed below random `-266.4 ± 10.3`):**

| Arm (8 lives, `r=18`) | Row 1,000 | Row 3,000 | Row 5,000 | `over` (`r / h`) | `bnd%` / `spr` | `err` (`near / far`) | `res` (`all / 1k`, `/std(r)`) | `||w||` (`pk`) |
|---|---|---|---|---|---|---|---|---|
| **Random `U([-1,1]^6)`** (`51706`, 40 eps) | `-251.9 ± 26.6` | `-295.5 ± 22.6` | **`-266.4 ± 10.3`** | — | `0%` / `.577` | — | — | — |
| `past_acts` (MAIN) | `-394.7 ± 20.5` | `-399.1 ± 18.0` | **`-377.2 ± 16.5`** | `+0.165` (`+.00 / +.16`) | `46.1%` / `.427` | `.210` (`.039 / .525`) | `.685 / .389` (`1.63sr`) | `6.7` (`14`) |
| `o_kappa` (hand-picked) | `-315.9 ± 28.2` | `-374.8 ± 27.0` | **`-380.9 ± 16.3`** | `+0.241` (`+.00 / +.24`) | `44.7%` / `.499` | `.243` (`.048 / .557`) | `.781 / .596` (`1.93sr`) | `9.4` (`16`) |
| `present_way` (MAIN, 380) | `-575.8 ± 39.2` | `-475.4 ± 55.3` | **`-472.5 ± 55.2`** | `-0.025` | `83.4%` / `.853` | `1908*` (TD²/var, mislabeled!) | `St 6.32 / Fr 6.41` (`7.23sr`) | `90.7` (`48708`) |
| `myopic` (`h = 0`, MAIN) | `-592.4 ± 9.5` | `-464.8 ± 38.1` | **`-501.6 ± 32.3`** | `-0.007` (`-.01 / .00`) | `81.4%` / `.253` | `.463` (`.095 / 1.431`) | `0` | `0` |

**Pre-registered guesses scored:**
- **Held:** ALL 4 arms ended well below `+1,500/ep`; `present_way` blew up `||w||` (`48,708`, peak `3.57M` at row 2k) and lost to `past_acts`; `o_kappa` tied `past_acts` (`-381` vs `-377`); `res_1k / std(r) > 0.8` (`1.63–1.93`); `myopic` locked hard into corners (`bnd 81–99%`, `uR` up to `25,610×`, `min spr = 0.001`).
- **Refuted:** Expected `myopic` (`+200..+900`) and `past_acts` (`+400..+1,300`) to be positive — ALL 4 arms finished worse than uniform random (`-266.4`). Also refuted my guess that fact RMSE is larger at chosen acts than random acts (strictly causal `51713` shows chosen-act RMSE is **smaller**, `0.48–0.73×` random, because random acts are untried and underclaimed!).

**Answers to Lead's 4 diagnostic questions (`b3a6a0a9`, jobs `51706` & strictly causal pre-update `51713`):**
1. **Speed profile (`51706`, 32 envs, `67.59 ms/step` with CUDA syncs, `53 ms` async):** NOT FLOPs of the 3,209-weight net — 85% is small-matrix ROCm linear algebra + Python kernel-launch overhead: `mem_18 + mem_19` (`21.56 ms`, `31.9%`: `hipSOLVER` `eigh`/`cholesky` + `jeffreys_posterior_t` `searchsorted` run twice), `lstd_solve` (`17.32 ms`, `25.6%`: single-threaded CPU `solve_ex(24, 129, 129)` + sync every row), `act` + `q_refresh` (`18.55 ms`, `27.5%`), `env_step` (`4.72 ms`, `7.0%`), `dist_uR` (`3.48 ms`, `5.1%`), `lstd_add` (`1.95 ms`, `2.9%`).
2. **Q1 — Facts' error at chosen vs random acts in the SAME state (strictly causal pre-update `51713`, 200 ep-3 states, 64 random acts/state):**
   - Fact RMSE is **SMALLER** at chosen acts than at random acts: `past_acts` pay RMSE `0.282` vs `0.589` (`0.48×`), landing RMSE `1.347` vs `1.857` (`0.73×`); `myopic` pay RMSE `0.346` vs `0.537` (`0.64×`), landing RMSE `1.927` vs `2.927` (`0.66×`).
   - **Signed bias is the trap:** at chosen acts `r_hat - r_true ≈ 0` (`+0.007` past, `+0.033` myopic) while `past_acts` overclaims landing worth `h(o_hat') - h(o_true') = +0.358`; at **random untried acts** in the same state, the model **strongly underclaims both** (`r_hat - r_true = -0.266` past / `-0.243` myopic; `h(o_hat') - h(o_true') = -0.654` past) — creating a `+1.01/step` fake barrier against untried acts even when random acts actually pay MORE (`-0.317` vs chosen `-0.416`)!
   - **One-step pay ceiling (`51706`, measurement-only exact MuJoCo physics, 3 lives × 1,000 steps, best of 45 acts):** `true_r_only` (`h = 0`) gets only **`-45.2`** (lives `-186.0, +19.6, +30.8`). One-step pay alone cannot make HalfCheetah run!
3. **Q2 — Separating "bad facts" from "bad worth" (`51713` + `51706`, measurement only):**
   - Under TRUE `(r_true, o'_true)` at the 200 ep-3 states: on `past_acts`, `chosen` beats random on `r + h_past` by `+1.423/step` (`corr = +0.457`) yet `best77 - chosen = +0.628/step` (and on true `r` alone `chosen` loses to random by `-0.099`, `best77 - chosen = +0.566`); on `myopic`, `chosen - rand = +0.082`, `best77 - chosen = +0.378` (`corr = +0.426`).
   - **Oracle-fact rollouts (`51706`):** Handing exact MuJoCo physics lifts `myopic` `-465 → -45.2` (bad facts + corner lock cost `~420`), and lifts `past_acts` `-439 → -111.2` (`-143.6, -150.0, -40.1`) — **WORSE than `h = 0` (`-45.2`)!** So **BOTH fail**: bad facts/underclaiming untried acts drop `-45 → -465`, AND `h_past` learned on `-400/ep` flailing rows is actively harmful even with exact physics!
4. **Q3 — Why `present_way` blew up (`51706` Part 3):**
   - **Reporting mistake (mine):** `present_way` had **NO `K=1` fact net** (standalone LSTD-Q on lived landings); `err = 1,907` printed `Q`'s squared TD error / `var(r)`, mislabeled next to the other arms' fact errors.
   - **Zero bookkeeping bug (`max|M_inc - M_exact| = 3.78e-5` at `t = 1500`, `~10^-9` relative):** Off-policy `M_q = lambda0 diag(0,I) + sum p_i (p_i - q_i)'` is **indefinite** when `a*(o'_i) != a_i` (`min_sigma(M_q) = 9.39e-5` at `t = 699 -> ||w|| = 195,991`), whereas on-policy `past_acts` on the **same trajectory** stays at `min_sigma = 0.682` (`7,260×` better conditioned). So off-policy linear LSTD-Q poles broke `present_way` before it could test 380.


---

## 17. Frozen 100k-Row Exposure Separation: Past Acts vs Present Way (`d = 128, 512, 2048`) & Visit-Law Singular Values (`4b2ffbaa`)

### 17.1 Pre-Registered Guesses (Written Before Launching Any Job)
**Setup (`hc_frozen_worth_v1.py`):** 100,000 lived HalfCheetah-v4 transitions from uniform random acts `U([-1,1]^6)` (`8` lives × `12,500` steps, seeds `1..8`, real `final_observation` on truncation, NO reset links), `K=1` fact net (`r=18, H=64, l0=1.0`) fit causally on those rows. On the same 100,000 rows, fit `(a) past_acts` `h(o)` and `(b) present_way` `Q(o, a)` (lived landings ONLY, 20 exact full-re-read policy iterations over all 100k rows) at `d ∈ {128, 512, 2048}`, then roll out 5 frozen greedy episodes (seeds `101..105`) with learnt facts and with the true 1-step body (measurement only). Plus exact small-body visit-law singular-value check.

1. **`(a) past_acts` (`h(o)` on 100k uniform random rows):**
   - Well-conditioned at all three widths (`min_sigma > 0.5`, `||w|| ~ 5–30`, `res_100k` drops modestly from `~0.65` at 128 to `~0.50` at 2,048).
   - Greedy rollout with learnt `K=1` facts: **`+50 to +400 / ep`** (beats `51680`'s `-377` and random `-266` cleanly once exposure is fixed, but capped because `h_past` values the random policy).
   - Greedy rollout with true 1-step body: **`+150 to +700 / ep`** across `d = 128..2,048` (beats `true_r_only` `-45` because `h_past` on uniform rows knows upright forward-momentum beats flipping).
2. **`(b) present_way` (`Q(o, a)` on 100k uniform random rows, exact full-re-read policy iteration):**
   - **`d = 128`:** Unstable / blows up or oscillates across policy iterations (`||w|| > 10^2–10^5`, `min_sigma < 1e-2`, delusional `rho`, greedy rollout **`-500 to +100 / ep`** under direct `Q`, poor even under true body).
   - **`d = 512` and `2,048`:** Less explosive than `128` (and possibly positive under true body: **`+200 to +1,000 / ep`** at `2,048`, **`0 to +500 / ep`** direct `Q` / learnt facts), **OR** still blows up from unweighted off-policy `A - B` indefiniteness (`min_eig(sym(M_feat)) < 0`). Even if stabilized at `2,048`, will remain **far below** a deep critic (`+6,000 to +11,000/ep`).
3. **Small-body exact visit-law singular-value check (Baird-style ergodic star + 200 random 10-state ergodic bodies):**
   - Without target visit weights ($d_\mu$): `min_eig(sym(M_feat)) < 0` on Baird-star and on `> 50%` of random bodies, with `min_sigma` collapsing `10×–1,000×` and policy iteration hitting poles.
   - With exact target visit weights ($d_\pi$): `min_eig(sym(M_feat)) > 0` on **100%** of bodies (Dirichlet form PSD theorem), zero poles, `min_sigma` bounded cleanly away from zero.

### 17.2 Pre-Registered Guesses for Astra's Positive Averaging Arm (`32bce578`, Written Before Running)
- **Setup (`hc_pos_avg_v1.py`):** Same 100k frozen rows (`/var/tmp/oab/neon/rand100k.npz`), existing `PlaceholderQFeatures` $\psi(s,a)$ mapped via $b(s,a) = \operatorname{softmax}(\psi(s,a))$ (no added scale/temperature), zero ridge, constant gauge $u_0 = 0$, $Q(s,a) = b(s,a)' u$, exact differentiation through `softmax`, evaluated at `d ∈ {128, 512, 2048}`. Also computes centered whitened feedback $\|A_c^{-1/2} X_c' Y_c A_c^{-1/2}\|_2$ and $\sigma_{\min}(I - \cdot)$ for the signed `(b)` arm.
- **Guesses:**
  1. **Zero instability:** `pos_avg` is 100% pole-free at all `d = 128, 512, 2048` with strictly positive $\lambda = \sum_i \min_j D_{ji} \in [0.01, 0.5]$ and strong Dobrushin contraction $\tau(DY) < 0.7$.
  2. **Rival attack (softmax smoothing / mapping bias):** Softmax over raw $\psi$ (`arcsinh(o)` in `[-4,4]`, `tanh` in `[-1,1]`) spreads mass smoothly across contents, washing out sharp action/posture contrasts (`res ~ 0.65–1.0`, small `span(Q)` relative to mapping bias `E[Var_{b_i}(u)]`). Frozen greedy rollouts will be stable (never wild like signed `(b)`) yet weak (`-250 to +200 / ep` direct `Q`, `-150 to +300 / ep` with true 1-step body).
  3. **Signed arm feedback norm:** $\|A_c^{-1/2} X_c' Y_c A_c^{-1/2}\|_2 > 1.0$ (`1.5–10+`) at all three `d`, confirming off-policy amplification in the signed solve.

### 17.3 Results (`51714`–`51718`, `51737`–`51739`) & Verdict

- **Shared frozen dataset (`51714`):** 100,000 uniform random transitions (`8 × 12,500`, `96` eps, mean return `-269.6 ± 6.7`, `std_r = 0.6613`); `K=1` (`r=18, H=64`) held-out 2k fresh random rows `L_err/L0 = 0.1239` (`pay = 0.1721`, `pay RMSE = 0.2810`, `land RMSE = 1.3356`).
- **Frozen greedy rollouts (5 eps, seeds `101..105`; references: `myopic + learnt K=1 = -596.3 ± 30.3 [bnd 95%]`, `myopic + TRUE 1-step = -133.2 ± 13.2 [bnd 3%]`, random `-269.6 ± 6.7`):**

| Worth Read (100k random rows) | `d = 128` (`51716`/`51737`) | `d = 512` (`51717`/`51738`) | `d = 2,048` (`51718`/`51739`) |
|---|---|---|---|
| **`(a) past_acts`** fit (`rho / \|\|w\|\| / res / min_s(M)`) | `-0.266 / 7.1 / 1.32(1.99sr) / 124.4` | `-0.267 / 12.8 / 1.43(2.16sr) / 45.6` | `-0.267 / 29.2 / 1.67(2.53sr) / 7.59` |
| — `(a) past + learnt K=1` | **`-468.1 ± 64.2`** (`bnd 62%`) | **`-481.8 ± 72.7`** (`bnd 55%`) | **`-540.2 ± 28.3`** (`bnd 67%`) |
| — `(a) past + TRUE 1-step` | **`-251.8 ± 9.1`** | **`-31.8 ± 7.8`** | **`-141.5 ± 25.3`** |
| **`(b) present signed`** fit (`rho / \|\|w\|\| / res / \|\|W\|\|_2 / smin(I-W)`) | `+0.437 / 4.6 / 1.19(1.79sr) / 1.90 / 5.41e-3` | `+2.998 / 33.2 / 2.97(4.49sr) / 2.89 / 2.07e-3` | `+2.837 / 26.5 / 1.77(2.68sr) / 4.44 / 3.98e-3` |
| — `(b) present direct argmax Q` | **`-480.3 ± 22.5`** (`bnd 90%`) | **`-525.7 ± 41.0`** (`bnd 88%`) | **`-503.3 ± 37.7`** (`bnd 86%`) |
| — `(b) present + learnt K=1` | **`-292.5 ± 21.4`** | **`-459.2 ± 61.2`** | **`-330.6 ± 21.6`** |
| — `(b) present + TRUE 1-step` | **`-333.3 ± 21.2`** | **`-358.4 ± 23.4`** | **`-124.6 ± 16.3`** |
| **`(c) pos_avg` (`b=softmax(psi)`, 0 ridge)** (`rho / span u/Q / res / tau / lam / bias`) | `-0.266 / .37/.07 / .663(1.00sr) / .0625 / .0173 / .0027` | `-0.268 / .38/.05 / .663(1.00sr) / .0612 / .0170 / .0020` | `-0.268 / .44/.04 / .663(1.00sr) / .0595 / .0169 / .0019` |
| — `(c) pos_avg direct argmax Q` | **`-461.4 ± 5.5`** (`bnd 80%`) | **`-438.0 ± 38.8`** (`bnd 73%`) | **`-515.3 ± 6.4`** (`bnd 82%`) |
| — `(c) pos_avg + learnt K=1` | **`-386.0 ± 21.9`** | **`-410.7 ± 19.8`** | **`-410.5 ± 19.9`** |
| — `(c) pos_avg + TRUE 1-step` | **`-84.2 ± 30.7`** | **`-118.1 ± 15.3`** | **`-125.0 ± 15.0`** |

- **Small-body exact visit-law check (`51715`):**
  - Baird-star (`S=7, d=6, c=2.0`): unweighted `d_mu` has `min_eig(symMf) = -0.7536` (`min_s(M) = 0.0292`; adding ridge `lambda_0 / n` crosses a zero eigenvalue pole!), whereas true visit weights `d_pi` certify `min_eig(symMf) = +0.00676 > 0` (`min_s(M) = 0.00422`, Dirichlet PSD -> zero poles for any ridge `>= 0`).
  - 200 random ergodic Q-bodies (`S=10, A=4, d=12`, ridge 0): `neg_sym = 1/200` unweighted (`min_s med 0.098`) vs `0/200` weighted (`min_s med 0.0087`, smaller because `d_pi` puts tiny mass on rare actions).
- **Pre-registered guesses scored:**
  - **Held:** `(c) pos_avg` is 100% pole-free with strictly positive `lambda ≈ 0.017`, strong contraction `tau(DY) ≈ 0.06`, and weak washed-out `Q` (`span(Q) = 0.04–0.07`, `res = 1.00sr`, `-84..-125` true body, `-438..-515` direct); signed `||W_white||_2 > 1` (`1.90 / 2.89 / 4.44`, `sigma_min(I - W) = 2–5e-3`); Baird-star unweighted `min_eig < 0` vs weighted `> 0`.
  - **Refuted:** Expected `(a) past + TRUE` (`+150..+700`) and `(b) present + TRUE` at `2,048` (`+200..+1,000`) to be positive — **EVERY SINGLE ONE of all 27 rollout cells is negative (`-31.8` best, most `-120` to `-540`)!** Also expected `(b)` at `128` to blow up on 100k rows (it converged cleanly in 6 iters, yet STILL hallucinated `rho = +0.44 / +3.00 / +2.84` and scored `-480..-526`!) and expected `> 50%` negative sym-eigs on random 10-state bodies (only `1/200` with `Dirichlet(0.3)`).
- **Clear verdict:** **This worth read itself fails even with 100k uniform random rows, 2,048 features, zero staleness, and the exact true 1-step body.** Signed `(b)` amplifies off-policy feedback (`||W||_2 = 1.9–4.4`, hallucinating `rho = +3.0` while scoring `-526`); positive averaging `(c)` eliminates instability completely (`tau = 0.06`, `rho = -0.268`) but softmax of raw random $\psi$ collapses `span(Q)` to `0.04–0.07` (`map_bias ≈ 20× var(Q)`), leaving `pos_avg + TRUE` nearly indistinguishable from `myopic + TRUE` (`-125` vs `-133`); and `past_acts` `(a)` residual grows with width (`1.99 → 2.53sr`). No fact-sharing fix can save this worth read.


---

## 18. Learnt Worth Features & Shared Closure Trunk on Frozen 100k Random Rows (`337baa4a`)

### 18.1 Pre-Registered Guesses (Written Before Launching Any Job)
**Setup (`hc_learnt_feat_v1.py`):** Same frozen 100k uniform random HalfCheetah-v4 rows (`/var/tmp/oab/neon/rand100k.npz`) + `K=1` facts (`k1_rand100k.pt`), plus 2,000 fresh held-out random rows (`seeds 901..908`) for leak-free closure error and within-dataset neighbor distance `d_rand_ref`. Evaluation: **16 frozen greedy episodes** (`seeds 101..116`) for direct/learnt-fact rollouts, **10 episodes** (`seeds 101..110`) for measurement-only true 1-step body rollouts; reporting `ret`, `bnd%`, `spr`, `||a||_2`, nearest-row distance `d_oa` & `d_a_at_o`, and linear closure error `(clos_feat, clos_pay)` on both random and learnt features.

1. **Closure error:** Random features (`d = 128, 512, 2048`) have high linear next-feature closure error (`clos_feat ~ 0.35–0.65`); learnt closure trunk `(b)` (`d = 128`, LayerNorm + joint pay/landing/next-feature loss) cuts `clos_feat` by `2–5×` (`~0.05–0.20`) on held-out random rows while fitting pay (`clos_pay ~ 0.15–0.25`).
2. **`(a1)` Small MLP `h_net(o)` (past acts, lived landings only, average-pay):** Bellman residual drops cleanly below random features (`~0.8–1.2 sr` vs `1.99–2.53 sr`); rollouts: learnt `K=1` `-300 to +100 / ep`, true 1-step body `-50 to +400 / ep`.
3. **`(a2)` Small MLP `Q_net(o, a)` (present way, lived landings only, NO penalty/clip/CQL):** Unpenalized offline deep Q overestimates thin hypercube corners (`bnd > 80%`, `||a||_2 > 2.1` vs random `1.41`, `d_oa > 1.3× d_rand_ref`), likely keeping `direct argmax Q_net` negative (`-450 to +100 / ep`) and `true 1-step` weak (`-200 to +400 / ep`).
4. **`(b)` Shared closure trunk (`d = 128`) + linear `(131)` worth:** `b_past` cuts residual (`~0.7–1.1 sr`) and matches/beats `a1` (`-350 to +50` learnt, `-50 to +350` true body); `b_now` improves closure over random features yet still suffers thin-corner extrapolation under unpenalized greedy max (signed PI `direct < 0`, `true -200 to +400`; positive-averaging `pos_avg` on learnt trunk stable but weak `-350 to +150`).
5. **Overall prediction:** Learnt features cut closure error and residuals sharply, showing random features were poor, **yet** thin-corner greedy extrapolation (`bnd 75–90%`, `d_oa` well above `d_rand_ref`) + random-only state coverage keeps unpenalized direct/learnt arms below or near zero.

### 18.2 Results (`51804`–`51807`, `51819`, `51820`) & Verdict

- **Held-out random-row distance reference (`51804`, 2k fresh random rows vs 10k subsample of 100k):** `d_oa = 2.326 | d_o = 1.684 | d_a@o = 1.922 | ||a||_2 = 1.389` (hypercube corner `= 2.449`).
- **Linear closure error (`51804`, `51807`; fraction of variance unexplained linearly, train 100k / held-out 2k):**
  - Random `phi(o)` (`d = 128 / 512 / 2048`): `clos_feat ho = 0.644 / 0.653 / 0.655` | `clos_pay ho = 0.381 / 0.358 / 0.332`.
  - Random `psi(o,a)` (`d = 128 / 512 / 2048`): `clos_next_phi(o') ho = 0.228 / 0.248 / 0.236` | `clos_next_psi(o',0) ho = 0.214 / 0.236 / 0.224` | `clos_pay ho = 0.203 / 0.185 / 0.131`.
  - **`(b1)` learnt closure trunk `f(o)` (`d = 128`):** `clos_feat = 0.443 / 0.438` (`1.47×` lower than random `0.644`), `clos_pay = 0.314 / 0.285`, trunk facts held-out `L_err/L0: do = 0.0754, pay = 0.1010`; `(131)` `rho = -0.267, ||w|| = 89.6, res ho = 1.554 (2.35sr)`.
  - **`(b2)` learnt closure trunk `g(o,a)` (`d = 128`):** **`clos_next_g(o',0) = 0.0917 / 0.0949` (`2.26×` lower than random `0.214`!)**, **`clos_pay = 0.0291 / 0.0251` (`8.1×` lower!)**, trunk facts held-out `L_err/L0: do = 0.0569, pay = 0.0268`. Under signed PI (`12` iters): `rho = +1.375, ||w|| = 58.3, res = 1.218 (1.84sr), clos_now tr/ho = 0.242 / 0.297`. Under Astra `pos_avg`: `rho = -0.270, span(u/Q) = 0.19 / 0.005, tau = 0.0021, lam = 0.663, res = 0.661 (1.00sr)`.

- **Frozen greedy rollouts (`16` eps seeds `101..116` direct/learnt, `10` eps seeds `101..110` true 1-step body; random `-269.6 ± 6.7`, `myopic + TRUE = -133.2 ± 13.2`):**

| Arm (`d = 128`, 100k random rows) | Eval mode | Return (`mean ± SE`, `med`, `max`) | `bnd%` / `\|\|a\|\|_2` | `d_oa` / `d_o` / `d_a@o` |
|---|---|---|---|---|
| **Ref: fresh random rows** | — | `-269.6 ± 6.7` | `0%` / `1.39` | `2.33 / 1.68 / 1.92` |
| `myopic + K=1` (`51716` / `51819`) | cont / `46-cand` | `-596.3 ± 30.3` / `-368.8 ± 10.2` | `95% / 6.8%` (`1.93`) | `2.14 / 1.25 / 2.34` (`46-c`) |
| `myopic + trunk_q own` (`51820`) | cont / `46-cand` | `-210.9 ± 0.6` / `-175.2 ± 7.7` | `33%` (`1.52`) / `2.5%` (`1.40`) | `2.30 / 1.79 / 2.28` (`46-c`) |
| **`(a1)` MLP `h_net(o)`** (`51805`, `51819`) | `K=1` cont / `46-c` | `-663.8 ± 45.8` / `-332.5 ± 13.8` | `70%` (`2.19`) / `6.1%` (`1.86`) | `2.95/2.16/2.59` / `1.91/1.27/2.18` |
| — **`(a1)` MLP `h_net(o)` + TRUE 1-step** | `46-cand` (10 eps) | **`+246.9 ± 91.8`** (`+269.7`, `+629.2`) | `4.8%` / `1.35` | `2.59 / 1.99 / 1.92` |
| **`(a2)` MLP `Q_net(o,a)`** (`51806`) | direct / `K=1` (`78-c`) | `-740.8 ± 18.9` / `-376.0 ± 10.9` | `97%` (`2.42`) / `5.1%` (`1.89`) | `3.60/2.66/2.82` / `1.99/1.34/2.17` |
| — **`(a2)` MLP `Q_net(o,a)` + TRUE 1-step** | `46-cand` (10 eps) | **`+68.6 ± 40.2`** (`+26.6`, `+286.7`) | `3.8%` / `1.46` | `2.85 / 2.23 / 1.99` |
| **`(b1)` trunk `f(o)` + `(131)`** (`51807`, `51819`) | own / `K=1` cont | `-579.1 ± 0.8` / `-572.0 ± 39.7` | `87% / 81%` (`2.33`) | `2.91/2.08/2.63` / `3.04/2.22/2.68` |
| — `(b1)` trunk `f(o)` + own / `K=1` (`46-cand`) | `46-cand` | `-374.6 ± 9.3` / `-373.1 ± 9.5` | `6.4% / 6.1%` (`1.92/1.88`) | `1.81/1.06/2.55` / `2.02/1.31/2.16` |
| — **`(b1)` trunk `f(o)` + TRUE 1-step** | `46-cand` (10 eps) | **`+48.3 ± 49.5`** (`+95.3`, `+225.3`) | `4.4%` / `1.38` | `2.57 / 1.95 / 1.96` |
| **`(b2)` trunk `g(o,a)` signed** (`51807`, `51820`) | direct / `K=1` / own (`46-c`) | `-404.8 ± 5.7` / `-372.0 ± 11.0` / `-302.3 ± 9.2` | `66%` (`2.06`) / `5%` (`1.89/1.76`) | `2.92/2.31/2.11` / `1.96/1.20/2.14` |
| — **`(b2)` trunk `g(o,a)` signed + TRUE 1-step** | `46-cand` (10 eps) | **`+330.3 ± 142.1`** (`+193.4`, `+1,250.5`) | `4.6%` / `1.48` | `2.68 / 2.08 / 1.99` |
| **`(b2)` trunk `g(o,a)` `pos_avg`** (`51807`) | direct / `K=1` / TRUE | `-208.9 ± 0.3` / `-378.5 ± 8.5` / `-131.6 ± 6.8` | `33%` (`1.55`) / `7.6%` / `3.3%` | `2.66/2.12/2.34` / `2.20/1.68/2.08` |

- **Pre-registered guesses scored:**
  - **Held:** Learnt closure trunks cut closure error sharply (`0.644 → 0.438` on `f(o)`; `0.214 → 0.095` and `clos_pay 0.203 → 0.025` on `g(o,a)`); `(a1)+TRUE` (`+246.9`) and `(b2)+TRUE` (`+330.3`) jumped cleanly above zero (all 4 learnt-feature arms positive under true 1-step body vs every random-feature arm negative!); direct `argmax Q` slammed into thin corners (`bnd 66–97%`, `||a|| 2.06–2.42`, `d_oa 2.92–3.60` vs random `2.33`, scoring `-741 / -405`).
  - **Refuted:** Expected `46-cand` matched control (`51819`/`51820`) to rescue learnt-fact rollouts into positive territory once thin corners were removed — it did NOT (`-302` to `-375` vs `+247 / +330` true body!). Even with `trunk_q`'s own `do L_err/L0 = 0.057, pay = 0.027` facts (`myopic -175.2` near true `-133.2`), adding `v(o_hat')` dropped `-175 → -302` because `argmax` over 46 interior draws still exploits the 5.7% landing error (`||a|| = 1.76–1.93` vs true-body `1.35–1.48`).
- **Clear two-part finding:** (1) **Features WERE the worth bottleneck** — learning closure features flips linear `(131)` from `-333` (random `d=128`) to **`+330.3` (`max +1,250.5`)** under true 1-step physics (`(a1)` MLP `+246.9`, `(a2)` `+68.6`, `(b1)` `+48.3`). (2) **Unpenalized `argmax` over learnt models kills every positive worth** via TWO mechanisms: thin-corner extrapolation (`bnd 66–97%, ||a|| 2.1–2.4`, costing `200–330` pts) AND adversarial exploitation of even 5.7% interior landing error (`+330 → -302`, `||a|| 1.76` vs `1.48`).


---

## 19. Test A (Evidence-Fitted Last-Layer Bayes Mean on Frozen `(b2)` Trunk) & Test B (Live `(b2)` Closure Trunk Agent) (`040726a9`)

### 19.1 Pre-Registered Guesses (Written Before Launching Any Job)
1. **Test A (Frozen 100k rows, exact MacKay evidence Bayes mean for last layer on `(b2)` trunk `g(o, a)`):**
   - At `N = 100,000 >> d = 128`, MacKay evidence finds light shrinkage ($\gamma \approx 120–127$ of 128), reducing overrating slightly (`10–30%`) relative to OLS while still overclaiming landing worth at chosen acts (since the trunk `g(o,a)` stays one point reading).
   - 16-ep returns: `(A1)` Bayes `(r, Delta o)` + `max Q(o_hat'_B, a')` (`46-cand`): **`-330 to -180 / ep`** (slightly better than `51820`'s `-302.3`, still `< 0`); `(A2)` purely linear Bayes `(r, z'_now)` -> `r_hat_B + w_q' z'_hat_B`: **`-380 to -100 / ep`** (`cont` still hits corners `bnd > 60%`, `46-cand` slightly cleaner, still `< 0`).
2. **Test B (Live `(b2)` closure trunk + linear worth, updating every row, ZERO noise, 8 lives, seeds `1..8`, 5,000 rows):**
   - **Speed & solve cadence:** `8` batched lives run in **`~4–12 ms/step`** (`5–10×` faster than `385`'s `53 ms/step`); `solve_every = 1` vs `solve_every = 10` matches within `±30 pts` on rows `0..2,000`.
   - **`B_past_direct`** (on-policy linear past-acts worth on `g(o, a)`): pole-free (`min_sigma > 0.3`), improves on `385`'s `-377` by fitting `-0.1 ||a||^2`, landing around **`-350 to -100 / ep`** (may beat random `-266.4` via lower torque cost, unlikely to run `> 0`).
   - **`B_now_direct` & `B_now_facts`** (off-policy linear present-way worth on `g(o, a)`): off-policy `M = A - B` still hits near-zero singular values (`||w||` spikes) and corner-pins (`bnd > 75%`), scoring **`-550 to -250 / ep`** (below random `-266.4`, triggering row-3,000 stop if gap grows).

### 19.2 Results (`51835`–`51837`, `51842`, `51843`) & Verdict

**Test A (`51835` — Frozen 100k rows, exact MacKay evidence-fitted Bayes last layer vs OLS on `(b2)` trunk `g(o, a)`):**
- **Evidence hyperparameters:** `Gram lam_min = 0.00 (LayerNorm), lam_max = 44,203`; `[phys 18]` `alpha/beta med = 0.16 (max 0.9), gamma = 117.4/128`; `[z'_now]` `alpha/beta = 0.02, gamma = 123.6/128`; `[v_now]` `alpha/beta = 0.01, gamma = 124.9/128`. Held-out 2k `L_err/L0`: Bayes `do = 0.0542, pay = 0.0241` vs OLS `0.0541 / 0.0241`.
- **16-ep frozen greedy returns (Bayes vs OLS — practically identical, all negative):**
  - `(A1) Bayes(r,do)+Q (46-c)`: **`-261.0 ± 7.2`** (`||a|| = 1.64, bnd 2.6%`) vs OLS **`-255.5 ± 7.3`**.
  - `(A2) Bayes(r,z') (cont)`: **`-577.7 ± 2.6`** (`bnd 99.7%, ||a|| = 2.45, d_a@o = 3.04`) vs OLS **`-577.2 ± 2.1`**.
  - `(A2) Bayes(r,z') (46-c)`: **`-378.6 ± 5.9`** (`||a|| = 1.97`) vs OLS **`-394.8 ± 9.1`**.
- **Forecast minus true at chosen acts beside 64 random acts (200 rollout states, measurement only):**
  - `A1_Bayes_phys_46c`: `pay(hat - true)` chosen `+0.065 (r_tr -0.242)` vs rand `+0.063 (r_tr -0.110)` | **`worth(hat - true)` chosen `+2.195` vs rand `+1.023`**.
  - `A2_Bayes_lin_cont`: `pay(hat - true)` chosen `+0.417` vs rand `+0.200` | **`worth(hat - true)` chosen `+2.931` vs rand `-0.819`** (OLS: `pay +0.411 v +0.188`, **`worth +3.166 v -0.754`** — Bayes trims only `7%` of the overclaim!).
- **Why Test A fails:** On 100k rows with `d = 128`, the last layer is already tightly determined (`gamma = 117–125/128`), and LayerNorm in the point-estimate trunk maps OOD corners onto the same fixed-radius sphere as covered rows, so last-layer Bayes shrinkage does not fall back to the prior at corners.

**Test B (`51836`, `51837`, `51842`, `51843` — Live `(b2)` closure trunk + linear `(131)` worth, 8 lives, seeds `1..8`, 5,000 rows, ZERO noise; vs `385` `past -377, present -473, myopic -502` and random `-266.4 ± 10.3`):**
- **`solve_every` speed & parity check (`51836`, 1,000 rows, 8 lives):** `b_past_direct` `se=1 / 10 / 25`: `32.1 / 20.6 / 20.4 ms/step`, returns `-501.2±53 / -389.0±72 / -532.1±30` (`bnd 88–94%`); `b_now_direct` `se=1 / 10 / 25`: `32.9 / 24.1 / 23.5 ms/step`, returns `-443.6±92 / -568.6±38 / -570.9±24` (`bnd 92–93%`, `pk ||w|| = 102k / 3.1k / 3.6k`). Solving every 10 steps saves only ~30% (autograd act-search + replay step take ~20 ms/step) and trajectories agree within ~1.3 SE (all fail identically).

| Live Arm (8 lives, seeds `1..8`, `d=128`) | Row 1k | Row 2k | Row 3k | Row 4k | Row 5k (`med`, `min`, `max`) | `bnd%` / `\|\|a\|\|` / `spr` | `res1k` / `\|\|w\|\|` (`pk`) / `rho` |
|---|---|---|---|---|---|---|---|
| `385` ref (`51680`, random `-266.4`) | `-395` | `-426` | `-399` | `-403` | `past -377 / pres -473 / myo -502` | `46–83%` | — |
| **`b_past_direct`** (`se=1`, `34.6 ms/s`, `51837`) | `-501.2` | `-498.9` | `-297.8` | `-249.0` | **`-265.3 ± 57.8`** (`-310`, `-415`, `+95` [4k `+215`]) | `67.0%` / `2.15` / `.419` | `4.13sr` / `36.8 (64)` / `-.369` |
| **`b_now_direct`** (`se=10`, `27.3 ms/s`, `51842`) | `-568.6` | `-377.0` | `-368.7` | `-283.0` | **`-298.1 ± 128.2`** (`-464`, `-550`, **`+538.8`**) | `71.0%` / `2.16` / `.791` | `2.30sr` / `35.4 (101k)` / `+.211` |
| **`b_now_facts`** (`se=10`, `25.4 ms/s`, `51843`) | `-197.0` | `-194.6` | `-147.1` | `-188.6` | **`-178.1 ± 32.3`** (`-149`, `-350`, `-94`) | `4.8%` / `1.27` / `.288` | `1.76sr` / `9.5 (7.7k)` / `+1.80` |

- **Pre-registered guesses scored:**
  - **Held:** Test A Bayes shrinkage was tiny (`gamma = 117–125/128`), barely changing returns (`-261 v -256`, `-578 v -577`) or overrating (`+2.93 v +3.17`, `-7%`); Test B beat `385` (`-377..-502`) on all three arms while EVERY arm's mean stayed negative (`-178` to `-298`, near or below random `-266.4`); `b_past_direct` stayed pole-free (`min_s = 0.95`); `b_now_direct` still hit off-policy `||w||` spikes (`pk 100,574`) and pinned `71%` at bounds.
  - **Partial surprise:** `b_now_direct` had 1–2 lives climb steadily to **`+538.8`** (`+325 → +513 → +539`, `SE = 128.2`), and `b_past_direct` had 1 life reach `+215.1` at row 4k — showing living self-correction CAN occasionally break positive on individual lives even with zero noise, while the median life (`-310` / `-464`) stays corner-locked! Meanwhile `b_now_facts` beat random (`-178.1`) solely via low torque (`||a|| = 1.27`, max life `-94`), not running.


---

## 20. Action-Shared Physics Trunk (`g_0(o) + G(o)a`, `r_0(o) + b(o)'a - a'C(o)a`) (`b0f3ddcd`)

### 20.1 Pre-Registered Guesses (Written Before Launching Any Job)
**Model (`hc_action_shared_v1.py`):** State trunk $z = f_\theta(o) \in \mathbb{R}^d$ (LayerNorm MLP on `arcsinh(o)`), with action-shared heads learnt purely from lived rows:
- Next features linear in torque: $\widehat{z'}(o, a) = g_0(o) + G(o) a$ (plus physical $\widehat{\Delta o}(o, a) = \Delta_0(o) + D_a(o) a$).
- Pay concave quadratic in torque: $\hat r(o, a) = r_0(o) + b(o)' a - a' C(o) a$, $C(o) = L(o) L(o)' + 10^{-4} I_6 \succ 0$.
- Worth linear in state features: $h(o) = w' f_\theta(o)$ via exact `(131)` on lived rows $\implies F(o, a) = \text{const} + (b(o) + G(o)' w)' a - a' C(o) a$ is a **strictly concave 6-D QP** on `[-1, 1]^6` (unique global maximum, solved to `< 1e-5` in ~8 projected coordinate-descent steps, zero autograd, zero candidate list!).
- Also tests advantage-corrected present-way `(131)` on the exact same pole-free matrix $M_{\text{past}}$: $\rho + V(o_i) - V(o'_i) = r_i + (\Delta Q_w(o_i, a^*_w(o_i)) - \Delta Q_w(o_i, a_i))$ (lived landings only!).

1. **Gate — Frozen 100k / held-out 2k check (`d = 128` and `d = 64` vs `(b2)` `do = 0.0569, pay = 0.0268, clos = 0.0949`):**
   - **Passes the gate cleanly:** `pay L_err/L0 ≈ 0.015–0.030` (matching or beating `(b2)`'s `0.0268`), `do L_err/L0 ≈ 0.055–0.085` (within `1–1.5×` of `0.0569`), `clos_next_f ≈ 0.08–0.16`.
   - **Frozen 16-ep free-box QP rollouts (no candidate list, no true physics):** `lin_myopic`: **`-100 to +50 / ep`** (`bnd < 15%`, beating `myopic + trunk_q`'s `-211`); `lin_past`: **`-100 to +250 / ep`** (`bnd < 25%`, first free-box learnt-fact rollout near/above 0!); `lin_now`: **`-150 to +400 / ep`** if fixed point contracts (risk of divergence if `G'w` feedback > 1, checked explicitly).
2. **Live 20,000-row run (if gate passes; 8 lives, seeds `1..8`, zero noise, `<= 5 ms/step`):**
   - **Speed:** `<= 5 ms/step` for 8 lives (`~1.5–2 min` for 20,000 rows).
   - **`lin_past` live:** median **`+200 to +1,200 / ep`**, **`5–8 / 8` lives `> 0`**, **`bnd = 10–35%`**.
   - **`lin_now` live (if stable):** median **`+400 to +2,000 / ep`**, **`6–8 / 8` lives `> 0`**, or loses to `lin_past` if RHS `G'w` over-amplifies.
   - **Baselines (`b_past_direct`, `b_now_direct` at 20,000 rows):** stay mostly corner-locked (`bnd 60–80%`), median `< 0` (`-450 to -100`), `1–3 / 8` lives `> 0`.
   - **Astra's `C`-pinning diagnostic (`fae8a6f4`, pre-registered before live runs):** Because `a_j^2 = 1` at every box corner, corner-locked lives (`bnd > 80%`) will show collapsed recent squared-action design eigenvalue `lam_min(Cov(a^2)) < 0.005` (vs `0.0889` for uniform random) and loose/drifting `C_diag` (far from true `0.10` or high spread), whereas interior lives (`bnd < 50%`) will keep `lam_min(Cov(a^2)) > 0.01` and `C_diag` pinned near `0.07–0.13`.

### 20.2 Results (`51853`, `51854`, `51872`, `51886`–`51888`) & Verdict

**1. Frozen 100k / held-out 2k gate (`51853`) — PASSED on physics accuracy, FAILED on worth + QP:**
- Held-out 2k vs `(b2)` (`do = 0.0569 | pay = 0.0268 | clos = 0.0949`):
  - **`d = 128`:** **`do = 0.0508 | pay = 0.0255 | clos_next_f = 0.0884`** (beats `(b2)` on all three metrics!), learnt `C` recovers HalfCheetah's true `-0.10 I_6` (`diag = 0.0847, off = 0.0051`).
  - **`d = 64`:** `do = 0.0703 | pay = 0.0323 | clos_next_f = 0.0919`, learnt `C` `diag = 0.0818, off = 0.0054`.
- Frozen `(131)` worth & 16-ep free-box QP rollouts:
  - `(lin_past)` (`d=128`): `rho = -0.2446, ||w|| = 136.58, min_s = 1.0, res = 2.3745 (3.59sr)`.
  - `(lin_now)` (advantage-corrected RHS `r + dq_st - dq_ac` on the same pole-free $M_o$): **diverged in 2 PI steps** (`||w||: 137 → 3,106 → 75,525` at `d=128`; `74 → 222 → 829 → 15,016` at `d=64`) and diverged to `Inf`/`NaN` live (`51854`), because `dq_st - dq_ac` grows linearly in `w` via `G(o)' w`. Dropped from live 20k runs.
  - Frozen rollouts (`d=128` / `d=64`): `lin_myopic = -219.6 ± 0.3 (bnd 32.9%, ||a|| 1.53)` / `-220.2 ± 0.9 (33.3%)`; `lin_past = -612.7 ± 12.1 (med -601.0, bnd 93.8%, ||a|| 2.39)` / `-705.6 ± 33.8 (80.0%)`; `d=128 lin_past + TRUE 1-st (10 eps) = -178.6 ± 7.7` (vs `(b2) + TRUE = +330.3`, `(b1) + TRUE = +48.3`). Even with `C` cleanly pinned at `0.0847`, `||w|| = 136.6` makes `p = b + G'w >> 2 C`, slamming the QP straight to corners.

**2. Speed & parity check (`51872`, `d = 128`, 8 lives, 1k rows):**
- Analytic `dQ/da` matches `torch.autograd.grad` to `max|q_diff| = 7.6e-6, max|g_diff| = 2.4e-6`.
- `lin_past` `se = 1 / 10 / 20` parity at row 1k: `-435.5±21 (med -461, bnd 67.9%)` / `-469.6±25 (-444, 65.1%)` / `-436.7±32 (-441, 67.5%)`; `slv` drops `13.67 → 0.50 ms/step`.
- Unrolled 6×6 Cholesky + 12 Gauss-Seidel sweeps (`51886` check on 128 random ill-conditioned PD 6×6 matrices): `max|a_diff| = 0.37, max|val_gap| = 0.038` (exact to `< 1e-6` on nearly diagonal learnt `C`, imperfect on severely ill-conditioned random `L L'`).
- Steady-state speed over 20k rows (8 lives, 100%-saturated shared GPU): `lin_past = 7.81 ms/step` (`7.47 ms/step` rows `1k→20k`, `156s` total; `4×` faster than `395`'s `27–35 ms/step`, slightly above the `5 ms` target due to shared-GPU host sync); `b_past_direct = 10.92 ms/step` (`218s`); `b_now_direct = 8.99 ms/step` (`180s`).

**3. Live 20,000-row equal-row comparison (`51886`–`51888`, `d = 128, se = 20`, 8 lives, seeds `1..8`, acts FREE in `[-1, 1]^6`, zero noise; bar = `0` for zero torque, random = `-266.4`):**

| Arm (`d=128, se=20`) | Row 1k | Row 5k | Row 10k | Row 15k | **Row 20k mean ± SE** (`min`, `max`) | **Row 20k med** | **Lives `> 0`** | **Row 20k `bnd%`** | `res1k` / `\|\|w\|\|` |
|---|---|---|---|---|---|---|---|---|---|
| **`lin_past`** (`51886`, action-shared) | `-424.1` | `-525.4` | `-475.3` | `-462.4` | **`-400.6 ± 19.4`** (`-472.7`, `-346.7`) | **`-383.5`** | **`0 / 8`** | **`74.6%`** | `1.54sr` / `44.0` |
| **`b_past_direct`** (`51887`, `(b2)` base) | `-387.9` | `-270.4` | `-191.7` | `-103.5` | **`-98.8 ± 83.3`** (`-525.1`, `+157.1`) | **`-66.1`** | **`3 / 8`** | **`51.8%`** | `3.28sr` / `69.0` |
| **`b_now_direct`** (`51888`, `(b2)` base) | `-535.1` | `-435.5` | `-57.1` | `-222.1` | **`-117.7 ± 99.5`** (`-551.4`, `+342.4`) | **`-56.8`** | **`3 / 8`** | **`46.8%`** | `2.19sr` / `141.1` |

**4. Astra's `C`-pinning diagnostic (`fae8a6f4`) on `lin_past` (`51886`) — CONFIRMED:**
- Uniform random reference: `lam_min(Cov(a^2)) = 0.0889`, true HalfCheetah `C_diag = 0.10`.
- Trajectory across 20k rows: `bnd` climbs `66.1% (1k) → 78.6% (5k) → 74.6% (20k)`; `lam_sq(all6 / 1k6)` collapses `0.0285 / 0.0285 (1k) → 0.0153 / 0.0095 (5k) → 0.0122 / 0.0086 (10k) → 0.0099 / 0.0062 (20k)` (`9–14×` below random; full 21-D quadratic `lam_sq_21 = 0.0099` equals 6-D diagonal `lam_sq` to 4 decimals — the diagonal squared terms are the exact weakest direction). Learnt `C_diag` drifts far below `0.10` with state spread larger than its mean: `0.292 (1k) → 0.080 (5k) → 0.064 (10k) → 0.052 (17–18k) → 0.075 ± 0.049 (st_sd 0.081)` at 20k.
- Per-life at row 20,000 (`lin_past`, all 8 lives negative & cornered):
  - Life 8: `ret -351.7 | bnd 84.3% | lam_sq(all/1k) = 0.0031 / 0.0000 | C_d = 0.0645 ± 0.0709`
  - Life 6: `ret -452.4 | bnd 82.4% | lam_sq = 0.0065 / 0.0025 | C_d = 0.0476 ± 0.0559`
  - Life 5: `ret -466.7 | bnd 78.7% | lam_sq = 0.0033 / 0.0054 | C_d = 0.0465 ± 0.0578`
  - Life 2: `ret -472.7 | bnd 76.1% | lam_sq = 0.0054 / 0.0092 | C_d = 0.0600 ± 0.0680`
  - Life 1: `ret -346.7 | bnd 74.2% | lam_sq = 0.0319 / 0.0190 | C_d = 0.0417 ± 0.0511`
  - Life 3: `ret -375.5 | bnd 69.9% | lam_sq = 0.0105 / 0.0066 | C_d = 0.0526 ± 0.0440`
  - Life 7: `ret -391.4 | bnd 66.3% | lam_sq = 0.0078 / 0.0057 | C_d = 0.0868 ± 0.0970`
  - Life 4: `ret -347.5 | bnd 64.7% | lam_sq = 0.0109 / 0.0015 | C_d = 0.1996 ± 0.2069`

**5. Pre-registered guesses scored & mechanistic verdict:**
- **Held:** Frozen physics gate passed (even beat `(b2)` on all three held-out metrics at `d=128`); `lin_now` diverged via linear `G'w` feedback; Astra's `C`-pinning warning held directly (all 8 lives corner-locked at `65–84%`, `lam_sq` collapsed to `0.0000–0.019`, `C_d` drifted to `0.042–0.065` in 6/8 lives and `0.200` in life 4 with `st_sd > mean`); baselines stayed negative on median (`-66 / -57`) with `3/8 > 0`.
- **Refuted (decisively!):** Expected `lin_past` to break out (`med +200..+1,200`, `bnd 10–35%`) and crush the baselines. The exact opposite happened: **`lin_past` stayed dead-locked at `-400.6` (`med -383.5, 0/8 > 0, bnd 74.6%`), losing by `+300 pts` to both unconstrained baselines**, which climbed steadily over 20k rows (`b_past_direct -388 → -99`, `med -66`, `bnd 87% → 52%`, `3/8 > 0`; `b_now_direct -535 → -118`, `med -57`, `bnd 92% → 47%`, `3/8 > 0`, peak life `+637` at 12k / `+342` at 20k).
- **Why the shared-act arm locked harder than the unconstrained trunk:** Two reinforcing faults. (1) **Astra's corner-`C` lock:** corners make `a_j^2 ≡ 1` indistinguishable from `r_0(o)`, collapsing `lam_min(Cov(a^2))` (`0.0000–0.009` vs `0.0889`) and letting `C_diag` drift to half its true value (`0.042–0.065`) with `st_sd > mean`, which inflates `0.5 C^{-1} p` and pins acts harder to corners. (2) **Linear tilt `G(o)' w` has no interior brake even when `C` IS pinned:** on frozen 100k rows with `C` cleanly pinned at `0.0847`, `||w|| = 136.6` still slammed `lin_past` to `bnd 93.8%` (`-613`), because pushing down one bad corner in a linear model tilts `G(o)' w` toward the *opposite* corner rather than the interior — whereas `b_past_direct` / `b_now_direct` can bend `Q(o, a)` down at bad corners and gradually shed bound saturation (`90% → 47–52%`).


---

## 21. Multi-Reading Audit on Lived `b_past_direct` & `b_now_direct` Rows (`002bc800`)

### 21.1 Framing Critique & Pre-Registered Guesses (Written Before Launching Any Job)
**Setup (`hc_multi_reading_v1.py`):** Replay `b_past_direct` and `b_now_direct` (`d = 128, se = 20`, 8 lives, seeds `1..8`, exact match to `51887`/`51888`) to `21,000` rows to save their exact lived trajectories `(o, a, r, o', a_next, valid_past)` to `/var/tmp/oab/neon/rows_{bpast,bnow}_21k.npz`. On each saved life, evaluate `M = 8` independent starts (seeds `101..108`) of the exact same `(b2)` trunk + `(131)` learner in **two complementary modes**:
1. **Fresh batch starts at `T ∈ {5k, 10k, 20k}`:** Fit 8 independent starts on `[0, T)` and score on the NEXT 1,000 lived rows `[T, T+1000)` on pay (`r`), landing (`do`), and lived worth closure (`r - rho + h(next) - h(now)`).
2. **Causally-carried starts from birth (`t = 0 → 21k`):** Evolve 8 independent starts causally every row on the exact same saved lived stream (matching 398's persistent reading identity!), scoring at `T ∈ {5k, 10k, 20k}` on `[T, T+1000)` AND tracking cross-checkpoint rank persistence (`[5k, 6k)` vs `[10k, 11k)` vs `[20k, 21k)`, and cumulative `[0, T)` vs `[T, T+1000)`).

**Attack on the framing (and sharper companion check):**
1. **On-support lived next-rows hide off-support acting disagreement:** Because the deterministic policy stays near a narrow visited cycle, 8 starts of the same smooth trunk trained on `[0, T)` will largely agree on `[T, T+1000)`. Yet acting compares candidate acts across `[-1, 1]^6` where lived rows are thin: two readings with nearly identical one-step forecast loss on lived rows can disagree sharply on `Q(o, a)` away from the lived cycle and pick completely different greedy acts.
2. **Better companion check (pure accounting on lived states, zero simulator calls):** Measure `Q_m(o, a)` spread across the 8 starts at **lived acts `a_lived`** vs **uniform random acts `a_rand`** vs **each start's own greedy `argmax_a Q_m(o, a)`**, plus greedy-act spread `||a*_m - a*_bar||` and leave-one-out **winner's curse** `Q_m(o, a*_m) - mean_{k!=m} Q_k(o, a*_m)`.

**Pre-registered guesses:**
1. **Spread vs common error on next 1,000 lived rows (`mean_single_MSE = common_MSE + spread`):**
   - Pay & landing: `spread / common_MSE` small (**`0.05–0.25`**) — starts mostly agree and share 80–95% of their error on lived next-rows.
   - Lived worth closure: larger spread (**`0.15–0.50`** on `b_past_direct`, **`0.30–1.50+`** on `b_now_direct` due to off-policy `M = A - B` amplification).
2. **Rank persistence (Spearman `rho` across the 8 starts):**
   - Pay & landing: weak (**`+0.05 to +0.35`**) both within-block (`[T, T+500)` vs `[T+500, T+1000)`) and across checkpoints (`5k → 10k → 20k`), because all 8 starts sit within a few percent of the same loss floor.
   - Worth closure: higher (**`+0.25 to +0.60`**), especially on `b_now_direct`.
3. **Running causal forecast-score weighting vs plain mean vs single learner:**
   - Plain equal-weight mean beats the average single learner by `~5–15%` (pay/landing) and `~15–40%` (worth closure).
   - Running causal Bayes weighting (`w_m ∝ exp(-sum_{u<t} NLL_m(u))` on 18-D `(r, do)`) collapses rapidly to ~1 dominant start (`ESS ≈ 1.0–1.5 / 8`), performing **worse than the plain mean** (and within `0–5%` of the average single start).
4. **Companion off-support `Q(o, a)` disagreement check:**
   - Even if starts agree on lived pay/landing (`spread / common < 0.25`), `Q_m(o, a)` spread at random/greedy acts will be **`2×–10×` larger** than at lived acts, with greedy-act spread `||a*_m - a*_bar|| > 0.5` and strong positive winner's curse (`> +0.3` per step), demonstrating that **on-support next-row agreement does NOT rule out a single-reading acting failure**.



### 21.2 Results (`51941`, `51942`, `51963`, `51965`, `51967`, `51968`) & Verdict

- **Saved lived trajectories (`51941` `b_past`, `51942` `b_now`):** Exact bit-for-bit deterministic replay of `51887`/`51888` extended to `21,000` rows (`8` lives, seeds `1..8`), saved to `/var/tmp/oab/neon/rows_{bpast,bnow}_21k.npz`.
- **On-support next-1,000 lived rows `[T, T+1000)` (`L = 8 lives × M = 8 independent starts = 64 trunks`; `single = common(mean) + spread` exact; `w18` = causal sequential 18-D `(r,do)` Gaussian NLL weighting; `wpay` = causal 1-D pay NLL weighting):**

| Mode & Arm | `T` | Metric | `single` | `common (mean)` | `spread` (`sp/cm`) | `w18` (`ESS`) | `wpay` (`ESS`) | `rank_rho` (`500v500` / `prior→1k`) |
|---|---|---|---|---|---|---|---|---|
| **CARRIED `b_past`** (`51963`) | `5k` | `PAY / DO / CL` | `.313 / .870 / 24.5` | `.242 / .574 / 18.9` | `.071(.48) / .296(.34) / 5.61(.37)` | `.260 / .844 / 24.8` (`1.00`) | `.249 / .533 / 23.6` (`1.00`) | `+.56/+.72/+.36` / `+.06/+.02/-.04` |
| — | `10k` | `PAY / DO / CL` | `.129 / .355 / 16.6` | `.114 / .294 / 10.7` | `.015(.16) / .060(.24) / 5.98(.83)` | `.118 / .367 / 16.2` (`1.00`) | `.122 / .334 / 14.7` (`1.00`) | `+.49/+.68/+.47` / `+.39/+.08/-.21` |
| — | `20k` | `PAY / DO / CL` | `.077 / .199 / 19.4` | `.066 / .152 / 12.2` | `.011(.16) / .047(.27) / 7.21(.64)` | `.071 / .199 / 15.9` (`1.00`) | `.081 / .193 / 16.2` (`1.00`) | `+.55/+.75/+.43` / `+.09/+.02/+.11` |
| **FRESH `b_past`** (`51968`) | `5k` | `PAY / DO / CL` | `.287 / .597 / 23.4` | `.218 / .356 / 17.5` | `.069(.57) / .242(.42) / 5.89(.41)` | `.287 / .541 / 25.7` (`1.03`) | `.200 / .617 / 21.2` (`1.38`) | `+.56/+.57/+.36` |
| — | `10k` | `PAY / DO / CL` | `.140 / .653 / 17.9` | `.123 / .378 / 12.9` | `.016(.16) / .275(.37) / 5.05(.62)` | `.128 / .320 / 18.0` (`1.03`) | `.117 / .355 / 15.6` (`1.19`) | `+.28/+.75/+.41` |
| — | `20k` | `PAY / DO / CL` | `.166 / .418 / 22.9` | `.150 / .275 / 15.7` | `.016(.10) / .143(.42) / 7.25(.43)` | `.167 / .347 / 25.6` (`1.03`) | `.134 / .329 / 23.8` (`1.19`) | `+.60/+.53/+.65` |
| **CARRIED `b_now`** (`51965`) | `5k` | `PAY / DO / CL` | `.244 / .222 / 297` | `.228 / .199 / 45.7` | `.016(.08) / .023(.12) / 251(2.46)` | `.238 / .216 / 61.0` (`1.00`) | `.242 / .220 / 9.9` (`1.04`) | `+.29/+.39/+.86` / `-.02/+.30/+.14` |
| — | `10k` | `PAY / DO / CL` | `.436 / .351 / 32.5` | `.418 / .301 / 13.9` | `.018(.12) / .050(.14) / 18.6(1.01)` | `.452 / .365 / 102.5` (`1.00`) | `.396 / .334 / 110.6` (`1.06`) | `+.52/+.35/+.91` / `+.15/+.09/-.11` |
| — | `20k` | `PAY / DO / CL` | `.192 / .184 / 24.8k` | `.167 / .141 / 3.90k` | `.025(.16) / .043(.24) / 20.9k(2.29)` | `.143 / .164 / 138k` (`1.00`) | `.167 / .189 / 139k` (`1.02`) | `+.60/+.86/+.96` / `+.07/+.16/+.12` |
| **FRESH `b_now`** (`51967`) | `5k` | `PAY / DO / CL` | `.239 / .217 / 421` | `.223 / .196 / 55.7` | `.016(.08) / .022(.11) / 365(2.06)` | `.232 / .208 / 5.85` (`1.03`) | `.212 / .212 / 75.1` (`1.34`) | `+.51/+.36/+.80` |
| — | `10k` | `PAY / DO / CL` | `.346 / .381 / 47.8` | `.297 / .306 / 12.5` | `.049(.12) / .074(.19) / 35.3(1.72)` | `.225 / .290 / 164.6` (`1.03`) | `.212 / .310 / 162.6` (`1.34`) | `+.38/+.49/+.84` |
| — | `20k` | `PAY / DO / CL` | `.343 / .368 / 7.26k` | `.287 / .262 / 1.16k` | `.056(.10) / .107(.25) / 6.11k(3.13)` | `.394 / .329 / 56.1k` (`1.05`) | `.283 / .330 / 5.53k` (`1.48`) | `+.53/+.51/+.96` |

- **Cross-checkpoint rank persistence (same 8 carried starts across gaits):**
  - `CARRIED b_past` (`51963`): `5k→10k`: `pay +.03±.15 | do +.14±.13 | cl +.22±.15`; `10k→20k`: `pay +.07±.15 | do +.17±.08 | cl -.03±.12`; `5k→20k`: `pay -.21±.14 | do +.10±.17 | cl +.25±.13`.
  - `CARRIED b_now` (`51965`): `5k→10k`: `pay +.27±.13 | do +.03±.19 | cl +.28±.13`; `10k→20k`: `pay +.17±.15 | do +.12±.14 | cl +.10±.17`; `5k→20k`: `pay -.01±.19 | do +.40±.14 | cl +.23±.17`.
  - **Sharp split:** Within one 1,000-row window (`500v500`, same gait), rank correlation is strong (`+.36 to +.96`), **but across checkpoints (`5k→10k→20k`) and from prior `[0, T)` NLL to `[T, T+1000)`, rank correlation collapses near zero.** No single start is persistently the "true" reading across changing gaits.

- **Framing-critique off-support check (200 states from `[T, T+1000)`, zero simulator calls; gauge-centered `std_m(Q)` in `51968`/`51967`; winner's curse is identically gauge-invariant in all 4 jobs):**
  - **`FRESH b_past` (`51968`, gauge-centered):**
    - `T=5k`: `std(Q)` lived `0.511 →` rand `1.784` (**`3.49×`**) `→` greedy `1.248` (**`2.44×`**); `std(r)` `0.047→0.150` (**`3.16×`**); `std(do)` `0.505→1.062` (`2.10×`); `||a*_m - a_bar|| = 1.087`; **winner's curse `+1.669/step`**; `bnd 62.6% → 59.6%` (`ens_mean`).
    - `T=10k`: `std(Q)` `0.425 → 1.925` (**`4.53×`**) `→ 1.267` (**`2.98×`**); `std(r)` `0.027→0.148` (**`5.42×`**); `std(do)` `0.325→0.987` (`3.03×`); `||a*_m - a_bar|| = 1.023`; **winner's curse `+1.702/step`**; `bnd 62.4% → 59.3%`.
    - `T=20k`: `std(Q)` `0.544 → 2.162` (**`3.98×`**) `→ 1.803` (**`3.31×`**); `std(r)` `0.028→0.128` (**`4.59×`**); `std(do)` `0.355→0.943` (`2.66×`); `||a*_m - a_bar|| = 1.082`; **winner's curse `+2.529/step`**; `bnd 56.7% → 51.9%`.
  - **`FRESH b_now` (`51967`, gauge-centered):**
    - `T=5k / 10k / 20k`: `std(Q)` lived `10.96 / 4.60 / 6.65 →` greedy `11.34 / 5.22 / 9.73` (`1.03–1.46×`, already huge on-support from off-policy poles!); `std(r)` `1.30× / 1.95× / 2.49×`; `||a*_m - a_bar|| = 1.568 / 1.470 / 1.594`; **winner's curse `+2.588 / +2.379 / +7.379/step`** (`+4.40 / +2.30 / +12.29` in `CARRIED b_now` `51965`!); `bnd 47.4% → 38.2%` at 10k (`54.5% → 57.2%` at 20k due to pole domination).

- **Pre-registered guesses scored & verdict:**
  - **Held almost across the board:** Pay/landing `spread/common` was small (`0.08–0.42`, `75–92%` common error on lived next-rows); worth closure spread was much larger (`0.37–0.83` `b_past`, `1.01–3.13` `b_now`); cross-checkpoint and prior-to-future rank correlation collapsed near zero; causal forecast-score weighting collapsed to `ESS = 1.00–1.05/8` and **lost to the plain equal-weight mean** (blowing up `b_now` worth closure by `35×` at 20k); off-support `std(Q)` and `std(r)` jumped **`3.5×–5.4×`** (`b_past`), with greedy-act spread `0.8–1.6` and massive single-start **winner's curse `+1.3 to +2.5` (`b_past`) / `+2.3 to +12.3` (`b_now`) per step**!
  - **One surprise:** Within-window `500v500` rank correlation was much higher than predicted (`+.49 to +.96` vs `+.05 to +.35`), proving local gait-specific skill persists within a 1,000-row cycle even while failing to persist across gait shifts (`5k → 10k → 20k`).
  - **Bottom line:** HalfCheetah's failure is **NOT** 398's "pruning to the one true reading via running one-step forecast likelihood" — no single start is persistently best, and likelihood pruning collapses to `ESS=1` and hurts. Yet carrying multiple readings STILL matters for a different reason invisible on lived next-rows: **single-reading `argmax` exploits `3.5×–5.4×` off-support disagreement (`+1.5 to +2.5/step` winner's curse)**, which equal-weight averaging over whole readings (`mean_m Q_m`) directly cuts (and cuts worth closure MSE `35–84%`), even though the plain mean still leaves `bnd = 52%` on these rows.


---

## 22. Whole Readings (`v16`) vs Online Recurrence, Attention, and CTW in One Life (`a89fb052`)

### 22.1 Fairness Disclosure, Third Stream (`leaky`), & Pre-Registered Guesses (Written Before Any Run)

**What is unfair in `v16`'s favour on `384` and `swap`:**
- `v16` is handed the exact structural ontology of `384` and `swap`: (i) at most `13` discrete contents named by symbols, (ii) deterministic one-destination transitions `(content, symbol) -> content`, (iii) a shared per-symbol 3-kind subset prior (`stay / own name / other`) that directly rewards pure keep and pure overwrite laws, and (iv) an exact separate Jeffreys counter for `nw | a` assuming replacement depends only on `a`. Both `384` and `swap` live inside this class.

**Third stream chosen BEFORE seeing any result (`leaky` — continuous leaky-balance body):**
- Uses the exact same token interface (`a ∈ {0, 1}`, `w ∈ {0..8}`, `nw ∈ {0, 1}`, `T = 30,000`, `12` lives, seeds `1..4`) so unmodified `v16` and all rivals run identically.
- Hidden state is a **continuous scalar** `z_t ∈ R` (`z_0 = 0`). Each row:
  - Informed watch act: `a_t ~ Bernoulli(cut(0.15 + 0.70 * sigmoid(z_t)))`.
  - If `a_t = 1`: emit `w_t = 3 * y_t + u_t ∈ {0..8}`, where `y_t ∈ {0, 1, 2}` has `P(y_t | z_t) = softmax(2.0 * [-z_t, 0, +z_t])` and `u_t ∈ {0, 1, 2}` is independent uniform (`1/3` each), so exact `P_true(w_t | z_t) = P(y_t | z_t) / 3`.
  - Replaced flag: `nw_t ~ Bernoulli(REP[a_t])` (`0.02 / 0.03`).
  - Deterministic continuous state update: `z_{t+1} = 0` if `nw_t = 1`, else `z_{t+1} = 0.92 * z_t + a_t * 0.55 * (u_t - 1)`.
- Why it separates the classes: `z_t` is a continuous bell-shaped OU balance (`std ≈ 0.81`, zero bistable collapse, `~11k` bits of continuous-memory signal per 30k life) driven by additive increments `u_t - 1` (violating discrete named-content overwrite rules for `v16`), yet is **exact** for a 1-unit gated linear recurrence / GRU / LSTM and well within a 128-step causal Transformer's window (`0.92^64 = 0.005`).

**Pre-registered guesses (cumulative bits behind truth at 30k, mean over 12 lives, seeds `1–3`):**
1. **`384` (`v16` watch 30k means: `533, 477, 442`):**
   - `v16` wins decisively. `CTW`: **`3,500–8,000` bits** (misses long silent stretches beyond depth `m`). `GRU` & `LSTM`: **`1,200–3,500` bits** (`2.5×–7×` behind `v16` from early GD sample cost, closing the slope late). `Transformer` (`ctx = 128–256`): **`1,000–3,000` bits** (may beat GRU/LSTM via direct attention to the last `show`/`nw`, still loses `2×–6×` to `v16`).
2. **`swap` (`v16` watch 30k means: `142, 179, 391`):**
   - `v16` wins by an even larger multiple. `CTW`: **`4,000–9,000` bits**. `GRU` & `LSTM`: **`1,000–3,000` bits** (`4×–12×` behind `v16`). `Transformer`: **`1,200–3,500` bits** (parity across `nw` flips slightly harder than for recurrence).
3. **`leaky` (continuous state — `v16`'s assumption FALSE):**
   - **`GRU`, `LSTM`, and `Transformer` CRUSH `v16`!** `v16`: **`4,000–12,000` bits** (linear growth forever). `GRU` & `LSTM`: **`400–1,800` bits** (`3×–15×` better than `v16`). `Transformer`: **`500–2,000` bits**. `CTW`: **`3,500–9,000` bits** (loses badly to neural rivals from finite depth and 20-token branching).

### 22.2 Results (`52051`, `52067`–`52075`, `52088`–`52090`, `52104`–`52112`) & Verdict

- **Exact stream verification (`52051`):** `export_v16_streams.c` reproduced Lead's `v16` `watch` room-500 30k seed means bit-for-bit (`384`: `532.9, 476.5, 441.6` vs `533, 477, 442`; `swap`: `142.4, 179.4, 391.3` vs `142, 179, 391`).
- **Seed-4 tuning (never peeking at seeds `1–3`):**
  - `CTW`: `5` depths (`d ∈ {2, 4, 6, 8, 12}`) on seed 4 -> best `d=4` on `384` (`2,143.5`) & `swap` (`1,520.9`), `d=12` on `leaky` (`3,535.2`).
  - `GRU`, `LSTM`, `Causal Transformer`: **`12` settings each** on seed 4 (`8` in round 1 `52067`–`52075`, `4` refined in round 2 `52088`–`52090`; note an initial unregularized `d=64, R=2..4, wd=1e-4` sweep `52064`–`52066` overfit catastrophically to `3,265–13,280` bits and was cancelled). Well-regularized light replay (`d=32, wd=0.03–0.05, R=1, B=8–16, U=16–32, S=64`) won every cell:
    - `384`: `GRU cfg10` (`701.3`), `LSTM cfg9` (`713.3`), `TF cfg11` (`1,006.7`).
    - `swap`: `GRU cfg9` (`419.8`), `LSTM cfg9` (`419.7`), `TF cfg11` (`769.1`).
    - `leaky`: `GRU cfg5` (`1,236.3`), `LSTM cfg10` (`1,052.7`), `TF cfg9` (`2,080.3`).

- **Scored head-to-head on seeds `1–3` (`36` lives per cell, `30,000` rows, strictly pre-row bits behind truth; format: `mean [seed medians] / worst of 36`):**

| Body | Learner (compute/row) | `1k` mean / worst | `3k` mean / worst | `10k` mean / worst | **`30k` mean `[s1, s2, s3]`** | **`30k` seed medians** | **`30k` worst (of 36)** | `10k→30k` mean |
|---|---|---|---|---|---|---|---|---|
| **`384`** | **`v16` room 500** (`18.4 us` CPU) | **`106.2`** / `151.9` | **`153.5`** / `210.0` | **`264.1`** / `468.5` | **`483.7`** `[533, 477, 442]` | `351, 188, 191` | `1,166.4` | `+219.6` |
| | **`GRU`** `cfg10` (`65.4 us` GPU) | `385.0` / `826.4` | `512.5` / `956.9` | `623.3` / `1,107.8` | **`722.5`** `[720, 704, 743]` | `712, 679, 709` | `1,195.4` (`920, 933, 1195`) | **`+99.2`** |
| | **`LSTM`** `cfg9` (`61.3 us` GPU) | `352.0` / `862.3` | `475.6` / `1,047.5` | `612.1` / `1,201.5` | **`751.9`** `[747, 746, 763]` | `747, 771, 710` | `1,371.3` | `+139.8` |
| | **`TF`** `cfg11` (`58.1 us` GPU) | `241.9` / `353.0` | `424.5` / `521.4` | `713.1` / `838.5` | **`1,043.4`** `[1057, 1025, 1048]` | `1068, 1025, 1060` | `1,191.1` | `+330.3` |
| | **`CTW`** `d=4` (`0.16 us` CPU) | `215.4` / `307.8` | `440.4` / `504.2` | `989.5` / `1,068.4` | **`2,131.1`** `[2136, 2120, 2138]` | `2127, 2112, 2137` | `2,226.2` | `+1,141.6` |
| **`swap`** | **`v16` room 500** (`14.9 us` CPU) | **`101.3`** / `201.2` | **`131.8`** / `358.9` | **`176.2`** / `1,162.3` | **`237.7`** `[142, 179, 391]` | `131, 136, 129` | `2,325.4` | `+61.5` |
| | **`GRU`** `cfg9` (`59.3 us` GPU) | `235.7` / `425.2` | `282.7` / `494.2` | `357.4` / `558.7` | **`468.3`** `[455, 504, 445]` | `451, 487, 436` | **`669.1`** (`555, 669, 588`) | `+110.9` |
| | **`LSTM`** `cfg9` (`57.2 us` GPU) | `264.7` / `495.6` | `315.0` / `551.7` | `381.7` / `611.2` | **`490.4`** `[474, 520, 477]` | `457, 482, 432` | `749.3` | `+108.7` |
| | **`TF`** `cfg11` (`51.1 us` GPU) | `188.0` / `274.6` | `309.7` / `424.1` | `513.8` / `667.3` | **`797.5`** `[787, 808, 798]` | `778, 817, 804` | `960.5` | `+283.7` |
| | **`CTW`** `d=4` (`0.14 us` CPU) | `202.4` / `239.2` | `386.0` / `431.9` | `779.1` / `865.5` | **`1,541.2`** `[1542, 1525, 1556]` | `1525, 1508, 1553` | `1,682.8` | `+762.1` |
| **`leaky`** | **`LSTM`** `cfg10` (`57.5 us` GPU) | `321.0` / `406.8` | **`469.3`** / `540.8` | **`706.8`** / `820.9` | **`1,080.1`** `[1083, 1092, 1065]` | `1087, 1058, 1062` | **`1,278.3`** | **`+373.3`** |
| | **`GRU`** `cfg5` (`34.4 us` GPU) | `318.7` / `398.5` | `561.8` / `687.6` | `862.7` / `1,068.0` | **`1,280.8`** `[1295, 1289, 1258]` | `1291, 1272, 1258` | `1,442.0` | `+418.1` |
| | **`TF`** `cfg9` (`31.5 us` GPU) | `309.1` / `385.2` | `638.7` / `717.3` | `1,246.8` / `1,436.1` | **`2,144.3`** `[2134, 2166, 2133]` | `2122, 2156, 2151` | `2,347.6` | `+897.5` |
| | **`CTW`** `d=12` (`0.71 us` CPU) | **`211.1`** / `242.2` | `518.5` / `558.1` | `1,412.0` / `1,524.0` | **`3,563.2`** `[3568, 3568, 3553]` | `3570, 3557, 3543` | `3,759.1` | `+2,151.2` |
| | **`v16` room 500** (`102.1 us` CPU) | `221.4` / `240.6` | `632.7` / `709.0` | `2,094.8` / `2,239.5` | **`6,233.6`** `[6242, 6266, 6193]` | `6230, 6254, 6171` | `6,428.0` | `+4,138.8` |

- **Pre-registered guesses scored & verdict:**
  - **Held:** `v16` won `384` and `swap` on 30k mean and median; `CTW` lost badly on `384` (`2,131`) and `swap` (`1,541`); `Transformer` lost to `GRU`/`LSTM` on `swap` (`798` vs `468`/`490`); on `leaky`, every rival crushed `v16` (`6,234`, right inside our `4,000–12,000` prediction) and `LSTM`/`GRU` landed right inside `400–1,800` (`1,080` / `1,281`, `5.8×` and `4.9×` better than `v16`!).
  - **Surprises (our side nearly lost!):** Tuned `GRU` and `LSTM` beat our `1,000–3,500` predictions by `2×` (`723 / 752` on `384`, `468 / 490` on `swap` — only `1.5×–2.0×` behind `v16`!), **`GRU` actually beat `v16` on `384` late-life bits (`10k→30k`: `+99.2` vs `+219.6`)**, and **`GRU`/`LSTM` beat `v16`'s worst life by `3.5×` on `swap` (`669` vs `2,325`)** and on seeds 1–2 of `384` (`920/933` vs `1,166/1,152`)! Also `TF` (`2,144`) struggled more than `GRU`/`LSTM` on `leaky` (slightly above our `500–2,000` guess), and `CTW` (`2,131` / `1,541`) was sharper than our `3,500–9,000` guess while costing `< 1 us/row`.
  - **Bottom line:** `v16`'s genuine edge over online gradient-descent recurrence is **first-3k-row sample efficiency (`3×` fewer bits)** when its discrete-automaton prior matches the world (plus `3–4×` cheaper CPU compute on matching worlds). Its two major liabilities exposed here are **room-500 tail drops (`worst 2,325` on `swap`, worse late mean slope than `GRU` on `384`)** and **catastrophic linear misspecification (`6,234` bits, `102 us/row`)** on continuous latent dynamics where `LSTM`/`GRU` cope cleanly in one life.


---

## 23. Attacking `belief_bounded_v1` (`cd3f6050`)

### 23.1 Code Review, Two Harder Streams (`wide8`, `hybrid`), & Pre-Registered Guesses (Written Before Any Run)

**Code review of `belief_bounded_v1.c` (things that flatter it + scaling limits):**
1. **Hardcoded `nw | a` oracle bypass (line 106):** `belief_bounded_v1` predicts `nw` with a separate exact `Beta(1/2, 1/2)` counter per act `a`, never through its memory `m` — assuming `nw` never depends on hidden state, saving early bits and 2 Laplace output heads relative to neural nets that learn `nw` from memory.
2. **Factorized two-substep symbol feed (line 107):** `act(w/9)` then `act(10 + nw)` gives `nw = 1` its own shared transition matrix `A_{11}, c_{11}` across all 10 prior tokens. Our §22 nets received 20 unfactorized joint tokens `2*tok + nw`, splitting the ~25 early `nw = 1` events 10 ways.
3. **`M = 8` Bayes-weighted copies + `MA = 1` identity-retention prior vs `M = 1` constant-LR net:** §22 nets had only 1 copy and a fixed step size.
4. **Hardcoded `1024` static arrays & `O(M W NT^2 D^4)` scaling wall (lines 30, 67):** `T[16*1024]`, `H[W*1024]`, `HG[W*1024]` overflow if `N = D + NT*(D^2+D) + W*(D+1) > 1024` (already hit at `D = 8, NT = 30, W = 27` where `N = 2,411`), and the full-covariance Laplace update scales as `O(M W N^2) = O(M W NT^2 D^4)`.
5. **No process-noise / covariance floor + unsymmetrized `P` update (lines 44, 78–83):** Single-Gaussian EKF/Laplace shrinks `P` monotonically (`O(1/t)`), locking onto biased weights when `erf` is misspecified (explaining the steady `~23 bits/1k` late slope on linear `leaky`).

**Two harder streams fixed BEFORE running anyone (`T = 30,000`, `12` lives, seeds `1–4`):**
- **(a) `wide8` (`8` separate discrete contents, `W = 27` words, `NT = 30` symbols):** Hidden state `s ∈ {0..7}`, `a ~ Bern(0.25 + 0.08*s)`, `nw ~ Bern(REP[a])`. When `a = 1`, emit `w = 3*y + cue ∈ {0..26}` with `P(y = s | s) = 0.68`, `P(y = (s+1)%8 | s) = 0.12`, `P(y = 8 | s) = 0.08`, other 6 outcomes `0.02` each; independent `cue ∈ {0, 1, 2}` with `[0.76, 0.12, 0.12]` driving transitions `stay`, `(s+1)%8`, `(s+3)%8`. On `a = 0` (`tok = 27`), stay; on `nw = 1` (`tok = 29`), deterministic reflection `s <- 7 - s` (no simple reset; full dihedral `D_8` dynamics across 8 contents, `~20k` bits of signal).
- **(b) `hybrid` (discrete + continuous hidden parts simultaneously required, `W = 9` words, `NT = 12` symbols):** Hidden state `(mode ∈ {0, 1}, z ∈ R)`. `nw = 1` flips `mode <- 1 - mode` (and does NOT reset `z`!). Continuous `z <- 0.92 z + 0.55 a (u - 1)` where `u ~ Unif{0, 1, 2}` is `w % 3`. Word `y = w // 3` is drawn from `softmax(2.2 * [-s_eff, 0, +s_eff])` with `s_eff = (2*mode - 1) * z` (bilinear XOR/sign-flip product: knowing only `z` or only `mode` fails!). `a ~ Bern(0.25 + 0.50 * sigmoid(s_eff))`.

**Pre-registered guesses (30k mean over 36 lives, seeds `1–3`):**
1. **Part 1 (Upgraded nets: factorized input + `M = 8` Bayes mixture + warm-decaying LR + `Muon`/second-order option, tuned on seed 4 only):**
   - `leaky`: strong `LSTM`/`GRU` **passes `belief_bounded_v1` (`1,064`) cleanly** at **`650–900` bits**.
   - `384`: strong `GRU`/`LSTM` drops from `723` to **`480–620` bits** (dead heat or narrowly passing `belief_bounded_v1`'s `602`).
   - `swap`: strong `GRU`/`LSTM` drops from `468` to **`300–400` bits** (close race with `309`).
   - `Muon` / second-order gives `0–50` bits over warm-decaying `AdamW` + `M=8` Bayes mix (bulk of gain comes from factorization + `M=8` + warm decay).
2. **Part 2a (`wide8`, 8 contents, 30 symbols):**
   - `belief_bounded`: `D = 2` (`N=263`) struggles badly (**`6,000–15,000` bits**); `D = 4` (`N=739`) improves to **`1,500–4,500` bits** (`~1–3 ms/row` CPU); `D = 8` (`N=2,411`) hits the `O(M W NT^2 D^4)` wall (`~15–40 ms/row`, **`1,500–5,000` bits**).
   - Strong `GRU`/`LSTM` (`M=8`, GPU `~50–100 us/row`): **`1,200–2,800` bits** — crushes `D = 2`, beats or ties `D = 4/8` at `20×–300×` less compute/row. `CTW`: **`12,000–22,000` bits**.
3. **Part 2b (`hybrid`, discrete `mode` × continuous `z`):**
   - `belief_bounded`: `D = 2` (`N=101`) **fails catastrophically (`5,000–10,000` bits)** (linear readout cannot compute `mode * z`); `D = 4` (`N=289`) & `D = 8` (`N=953`) improve via `erf` nonlinearity to **`2,000–5,500` bits** (`D=4`) and **`2,000–6,000` bits** (`D=8`).
   - Strong `GRU`/`LSTM` (`M=8`): **crushes `belief_bounded` at ALL sizes (`D = 2, 4, 8`)** at **`1,000–2,200` bits** (`2×–5×` better!). `TF`: **`2,500–5,500` bits**; `CTW`: **`5,000–9,000` bits**.

### 23.2 Complete 5-Stream Results (`belief_grouped_v6` vs Universal Bayes Neural Portfolios, `e3eb2052`, `22291093`, `6451cf21`)

**Code-review & protocol updates adopted:**
1. **Hardcoded `nw | a` oracle bypass confirmed & removed:** Measured directly via `nw_gap` on `nn_rivals_v2.py`, the hardcoded `Beta(1/2, 1/2)` reply counter in `v1–v5` & `v16` gifted `+45 to +110` bits per 30k life on `384 / swap / leaky`. Lead pushed `belief_grouped_v6.c` (linear in symbols/words via `KEEP=3` grouped covariance, and predicting replies out of memory `m` with the same `word()` step). Removing the oracle bypass added `+25 to +95` bits on replies for `v6` (`nw = 38–41` at `D=2`, `51–65` at `D=4`, `83–109` at `D=8`), putting `v6`'s reply cost on par with `BAYES-lstm` (`nw = 62–113`).
2. **Scaling wall confirmed on `v3_gen` before switching to `v6`:** On `wide8` (`W=27, NT=30`), full-covariance `belief_bounded_v3_gen` (`52280`–`52284`) hit `742 us/r` (`D=2, N=263, 12,288` bits), `4,142 us/r` (`D=4, N=739, 8,420` bits), and **`41,089 us/r` (`41.1 ms/row`, `D=8, N=2,411` — overflowing `v3`'s static `1024` buffer)**. `v6` cut `wide8 D=8` to `4,430 us/r` (`9.3×` faster) and improved `wide8` scores across every `D` (`10,032 / 7,461 / 6,578`), while costing `+500` bits on `hybrid D=4` (`4,765` vs `v3_gen` `4,246`) and `+200` on `leaky` from dropping cross-group covariances.
3. **Zero per-problem tuning as headline (`6451cf21`):**
   - **`v6 BAYES(D=2,4,8)`:** exact per-life Bayes weighting `-log2(mean_D(2^{-b_D(l)}))` over `D ∈ {2, 4, 8}` (`M=8, B0=1, NB=4, SA2=0.3`).
   - **Neural rivals (`nn_rivals_v2.py --mode portfolio`):** ONE fixed universal portfolio across all 5 streams, weighed strictly causally row-by-row by exact sequential Bayes (factorized inputs `emb_tok + emb_nw`, warm-decaying LR, `lr_spread`, `AdamW` + 2nd-order 5-step Newton-Schulz `Muon`).
     - `BAYES-lstm` & `BAYES-gru` (`K = 4 × 8 = 32` models/life): `P0 (d=32 AdamW 1e-2 sp=2.0)`, `P1 (d=32 AdamW 3e-3 sp=2.5)`, `P2 (d=48 AdamW 5e-3 sp=2.5)`, `P3 (d=32 Muon 8e-3 sp=2.5)`.
     - `BAYES-tf` (`K = 3 × 8 = 24` models/life): `P0 (d=16 2L AdamW 3e-3 S=128)`, `P1 (d=32 2L Muon 1e-2 S=64)`, `P2 (d=32 2L Muon 5e-3 S=64)`.
     - Seed-4 exploratory settings tried before locking the universal portfolio: `10` (`tf`, where `Muon` beat `AdamW` on all 5 streams and `M=8` beat `M=1` by `50–4,031` bits) and `6–8` (`gru`/`lstm`, where factorized inputs + `M=8` + warm decay delivered the bulk of the gain while `Muon` helped `tf` and mixed on `lstm`/`gru`).

**Complete 5-stream benchmark (`seeds 1–3`, `30,000` rows, strictly pre-row bits behind truth; `n=36` lives unless noted):**

| Body (`Uniform` / `No-mem`) | Learner (`n`, compute/row) | `1k` mean | `3k` mean | `10k` mean | **`30k` mean (med / max)** | **`word` / `nw` 30k** |
|---|---|---|---|---|---|---|
| **`384`** (`49,758` / `6,993`) | **`v6 BAYES(D=2,4,8)`** (`n=36`) | — | — | — | **`414.6`** (`417.4` / `554.1`) | — |
| | `v6 D=2 / 4 / 8` (`65 / 114 / 579 us`) | `129/132/144` | `220/225/261` | `363/343/411` | `529.2 / 432.5 / 494.8` | `490/379/407` / `40/54/88` |
| | **`BAYES-lstm`** (`n=36`, `924 us` GPU) | `189.1` | `265.2` | `352.7` | **`453.2`** (`436.1` / `698.6`) | `388.7` / `64.5` |
| | `BAYES-gru` (`n=12`, `1332 us`) | `178.3` | `249.8` | `351.8` | `458.3` (`450.8` / `574.5`) | `381.2` / `77.1` |
| | `BAYES-tf` (`n=12`, `620 us`) | `213.5` | `343.4` | `576.2` | `898.8` (`898.4` / `979.0`) | `782.5` / `116.3` |
| | `CTW d=4` (`n=36`, `0.16 us`) | `215.4` | `440.4` | `989.5` | `2,131.1` (`2,125` / `2,226`) | — |
| **`swap`** (`62,217` / `5,358`) | **`v6 BAYES(D=2,4,8)`** (`n=36`) | — | — | — | **`202.9`** (`200.4` / `249.4`) | — |
| | `v6 D=2 / 4 / 8` (`81 / 138 / 681 us`) | `111/112/125` | `148/162/195` | `179/198/263` | `211.3 / 224.1 / 308.6` | `173/173/225` / `38/51/83` |
| | **`BAYES-lstm`** (`n=36`, `1373 us` GPU) | `149.4` | `184.9` | `228.9` | **`286.6`** (`270.3` / `452.8`) | `225.0` / `61.7` |
| | `BAYES-gru` (`n=12`, `1275 us`) | `155.9` | `200.0` | `256.4` | `310.5` (`298.8` / `395.2`) | `241.0` / `69.5` |
| | `BAYES-tf` (`n=12`, `587 us`) | `178.7` | `295.2` | `481.1` | `698.9` (`690.0` / `781.5`) | `596.5` / `102.4` |
| | `CTW d=4` (`n=36`, `0.14 us`) | `202.4` | `386.0` | `779.1` | `1,541.2` (`1,529` / `1,683`) | — |
| **`leaky`** (`32,124` / `6,449`) | **`v6 BAYES(D=2,4,8)`** (`n=36`) | — | — | — | **`554.3`** (`554.9` / `667.5`) | — |
| | `v6 D=2 / 4 / 8` (`89 / 156 / 734 us`) | `166/184/202` | `268/300/366` | `414/439/598` | `600.0 / 577.7 / 840.7` | `561/520/742` / `39/58/99` |
| | **`BAYES-lstm`** (`n=36`, `1521 us` GPU) | `210.6` | `365.2` | `591.2` | **`883.5`** (`878.7` / `1,021.1`) | `821.6` / `61.9` |
| | `BAYES-gru` (`n=12`, `1216 us`) | `221.1` | `378.4` | `641.9` | `997.7` (`990.2` / `1,163.8`) | `929.7` / `68.0` |
| | `BAYES-tf` (`n=12`, `241 us`) | `279.3` | `592.8` | `1,185.2` | `2,042.2` (`2,084.2` / `2,227.5`) | `1,952.0` / `90.1` |
| | `CTW d=12` (`n=36`, `0.71 us`) | `211.1` | `518.5` | `1,412.0` | `3,563.2` (`3,557` / `3,759`) | — |
| **`hybrid`** (`33,679` / `7,745`) | **`BAYES-lstm`** (`n=36`, `644 us` GPU) | `313.7` | `732.7` | `1,980.7` | **`4,261.0`** (`4,217.5` / `4,921.3`) | `4,193.2` / `67.8` |
| | **`v6 BAYES(D=2,4,8)`** (`n=36`) | — | — | — | **`4,439.0`** (`4,454.1` / `4,832.0`) | — |
| | `v6 D=2 / 4 / 8` (`90 / 149 / 688 us`) | `255/261/276` | `625/641/660` | `1770/1804/1862` | `4,862.6 / 4,765.4 / 4,442.1` | `4825/4712/4354` / `38/54/88` |
| | `BAYES-gru` (`n=36`, `859 us`) | `309.1` | `725.9` | `1,994.3` | `5,053.4` (`5,125.8` / `5,389.4`) | `4,985.5` / `67.8` |
| | `BAYES-tf` (`n=12`, `550 us`) | `334.0` | `809.9` | `2,305.8` | `5,804.4` (`5,787.7` / `6,060.6`) | `5,733.2` / `71.2` |
| | `CTW d=12` (`n=36`, `0.75 us`) | `289.2` | `730.9` | `2,175.4` | `6,136.6` (`6,136` / `6,293`) | — |
| **`wide8`** (`53,401` / `20,573`) | **`v6 BAYES(D=2,4,8)`** (`n=9` matched) | — | — | — | **`6,579.2`** (`6,562.9` / `6,895.6`) | — |
| | `v6 D=2 / 4 / 8` (`354 / 821 / 4430 us`) | `671/668/684` | `1704/1592/1630` | `4343/3676/3628` | `10,032.4 / 7,461.0 / 6,577.7` | `9992/7397/6468` / `41/65/109` |
| | **`BAYES-lstm`** (`n=36`, `1272 us` GPU) | `747.8` | `1,684.3` | `3,561.2` | **`6,618.1`** (`6,669.7` / `7,157.2`) | `6,505.1` / `113.1` |
| | `BAYES-gru` (`n=36`, `1117 us`) | `734.0` | `1,649.1` | `3,687.1` | `7,343.0` (`7,351.4` / `7,706.6`) | `7,197.9` / `145.1` |
| | `BAYES-tf` (`n=12`, `483 us`) | `830.5` | `2,080.4` | `5,266.3` | `11,373.6` (`11,421.2` / `11,641.7`) | `11,214.2` / `159.4` |
| | `CTW d=4` (`n=36`, `0.30 us`) | `706.3` | `1,797.5` | `4,884.1` | `13,274.2` (`13,242` / `13,663`) | — |

*(Note: `BAYES-lstm` compute/row sums all `K=4 × 8 = 32` models; a single `M=8` config `P1` runs at `135–320 us/r` GPU, vs `v6 D=8` at `4,430 us/r` CPU on `wide8`. On the exact same 9 matched `wide8` lives `l=0..2` across `s1–3` where `v6 D=8` ran: `v6 BAYES(D=2,4,8) = 6,579.2` [`med 6,562.9, max 6,895.6`] vs `BAYES-lstm = 6,550.3` [`med 6,529.2, max 6,946.9`] vs `BAYES-gru = 7,360.2`.)*

**Which rows carry the loss (`[DIAG]` late `10k..30k` `a=1` word loss breakdown):**
1. **Identical mechanistic split on BOTH `hybrid` and `wide8`:**
   - **Right after `nw=1` (`age 0–2`), `v6` wins decisively:** `hybrid` `v6 D=8` `0.300 b/r` vs `BAYES-lstm` `0.401 b/r`; `wide8` `v6 D=8` `0.384 b/r` vs `BAYES-lstm` `0.564 b/r`. `v6` has an explicit per-symbol transition matrix `A_{nw=1}` that immediately applies the reset/flip to `m`, whereas `LSTM` uses additive `emb_tok + emb_nw` and `S=64` truncated BPTT.
   - **Deep in a chain (`age 11+`, ~75% of rows), `BAYES-lstm` wins:** `hybrid` `age 11-30 / 31+`: `LSTM` `0.208 / 0.191 b/r` vs `v6 D=8` `0.255 / 0.239 b/r` (winning `10k..30k` by `~300` bits via multiplicative output gating on `(2*mode - 1)*z`); `wide8` `age 31+`: `LSTM` `0.281 b/r` vs `v6 D=8` `0.300 b/r` (`0.392 b/r` at `v6 D=4`).
2. **On `wide8`, 74–85% of all late word loss sits on `sharp (p > 0.37)` rows:** `v6 D=2` loses `1.00 b/r` on sharp vs `0.18 b/r` on flat; `v6 D=8` loses `0.435 b/r` (`2,125b`) on sharp vs `0.173 b/r` (`796b`) on flat; `BAYES-lstm` loses `0.469 b/r` (`2,297b`) on sharp vs `0.157 b/r` (`719b`) on flat. Neither side finishes locking onto all 8 dihedral states by row 30k.
3. **On `hybrid`, BOTH sides still lose `~2,280–2,580` bits in `10k..30k`:** neither `v6` (linear readout `R m`) nor `LSTM` (`S=64` replay windows starting with unknown `mode`) solves the bilinear discrete×continuous interaction cleanly.

**Pre-registered guesses scored:**
- **Held:** Upgraded nets slashed §22 losses dramatically (`384: 723 → 453`, `swap: 468 → 287`, `leaky: 1,080 → 884`, beating `v1` `602/309/1,064` on ALL three!); `BAYES-lstm` beat `v6` at every `D ∈ {2,4,8}` on `hybrid` (all 3 seeds); `v6 D=2` struggled badly on `wide8` (`10,032`) and `v3_gen D=8` hit our predicted `41 ms/row` wall; `CTW` landed right in our `12k–22k` (`wide8 13,274`) and `5k–9k` (`hybrid 6,137`) windows.
- **Refuted:** Expected `LSTM` to crush `v6` by `2×–5×` on `hybrid` (`1,000–2,200`) and get `1,200–2,800` on `wide8` — both streams proved far harder for 1-life GD than guessed (`LSTM` landed at `4,261` on `hybrid`, beating `v6 BAYES` `4,439` by `178` bits, and `6,618` on `wide8`, dead even with `v6 D=8` `6,578`). Also `v6` still kept a genuine lead over `BAYES-lstm` on `384` (`415 v 453`), `swap` (`203 v 287`), and `leaky` (`554 v 884`) even after removing the hardcoded `nw` oracle bypass.

### 23.3 Sealed Blind Streams (`blind1`, `blind2`) — One-Shot Unchanged Portfolio Scores (`bc25cb23`)

*(Generator kept sealed outside repository and notes until every learner is scored once on seeds `1–3`.)*

- **`blind1` (`W = 12`, `n = 36` lives, seeds `1–3`, No-memory `6,885.3` [med `6,848.3`, max `7,238.8`]):**
  - `BAYES-lstm` (`1,025 us/r`): `1k: 272.9`, `3k: 590.0`, `10k: 1,137.0`, **`30k: 1,831.9`** (`med 1,816.4`, `max 2,102.3`).
  - `BAYES-gru` (`1,127 us/r`): `1k: 283.8`, `3k: 612.3`, `10k: 1,239.0`, **`30k: 2,056.6`** (`med 2,049.5`, `max 2,175.5`).
  - `BAYES-tf` (`599 us/r`): `1k: 319.5`, `3k: 775.6`, `10k: 2,067.3`, **`30k: 4,661.1`** (`med 4,686.6`, `max 4,957.7`).
  - `CTW d=8` (`0.83 us/r`): **`30k: 4,761.3`** (`d=4: 4,876.6`).
- **`blind2` (`W = 16`, `n = 36` lives, seeds `1–3`, No-memory `8,961.3` [med `8,950.8`, max `9,328.9`]):**
  - `BAYES-lstm` (`1,390 us/r`): `1k: 386.1`, `3k: 952.9`, `10k: 2,337.8`, **`30k: 5,074.7`** (`med 5,078.1`, `max 5,414.1`).
  - `BAYES-gru` (`1,185 us/r`): `1k: 386.2`, `3k: 945.0`, `10k: 2,333.2`, **`30k: 5,077.1`** (`med 5,111.7`, `max 5,306.9`).
  - `BAYES-tf` (`454 us/r`): `1k: 425.2`, `3k: 1,035.9`, `10k: 2,789.1`, **`30k: 7,240.7`** (`med 7,248.9`, `max 7,410.5`).
  - `CTW d=8` (`0.70 us/r`): **`30k: 6,236.2`** (`d=4: 6,302.1`).


---

## 24. Late-Chain Age Audit of `v6` & Single-Setting Net Attack (`c669a348`)

### 24.1 Pre-Registered Guesses (Written Before Running Any Job)

**Part 1 — Separating the three mechanisms on `v6`'s own late-life (`10k–30k`) per-row word loss by age (`hybrid` and `wide8` only, `v6_age_audit.c`):**
We separate (A) `erf` squash / Gaussian projection drift (`g_bar`, `|m|/B`, counterfactual `cf_no_nh_squash`), (B) "nothing happened" (`nw=0`, `pass`) map slightly off compounding (`||A_{nw=0}-I||_F`, `||c_{nw=0}||`, `||A_pass-I||_F`, `||c_pass||`, consecutive-pass slope `k_pass`, counterfactuals `cf_nw0_id` and `cf_pass_id`), and (C) growing memory uncertainty where truth is sharp (`tr(Cov(m,m))`, `tr(S)`, exact variance-flattening split `Δ_unc = L_full - L_mean` and `Δ_mem_unc = L_full - L_no_mm`).
1. **`wide8` (`D = 2, 4, 8`):**
   - **(C) Growing memory uncertainty is NOT the main culprit:** `tr(Cov(m,m))` will grow slightly during consecutive `a=0` passes, yet `Δ_unc = L_full - L_mean` will be small or negative (`<= +0.02 b/r`) — `v6`'s `age 31+` loss is dominated by a drifted mean `m`, not variance flattening of a sharp correct mean.
   - **(A) Squash contraction + (B) imperfect "nothing happened" (`nw=0`, `pass`) maps drive the `age 31+` rise:** `g_bar < 0.90` on every symbol (twice per row!) and nonzero `||A_{nw=0}-I||_F, ||A_pass-I||_F > 0.1` cause `L_full` to climb with consecutive passes `k_pass` (`0 → 4+`). Setting `nw=0` and `pass` to exact identity (`cf_pass_id`) on frozen late weights will cut `age 31+` loss noticeably (`-0.02 to -0.08 b/r`), and `cf_no_nh_squash` will show how much is `erf` contraction alone vs map error.
2. **`hybrid` (`D = 2, 4, 8`):**
   - Loss actually decreases with `age` (`0.300 → 0.239` at `D=8`), so the `age 31+` gap vs `LSTM` (`0.239 vs 0.191`) is **primarily structural mean error** (`L_mean ≈ 0.23–0.24 b/r`: affine `c_u` + linear readout `R m` cannot flip the sign of `u` increments with `mode`), NOT growing uncertainty (`|Δ_unc| < 0.02 b/r`) and only mildly `nw=0` drift (`cf_nw0_id` saves `0 to 0.02 b/r`).

**Part 2 — Attacking the headline with ONE fixed neural setting (tested ONLY on the 5 known streams; sealed pair is spent for nets):**
Root causes identified in `nn_rivals_v2.py`: (1) `refresh_len = 64` wiped `h_cur` every 16 rows (a 64-step window lobotomy destroying long chains and slow regimes!), (2) additive `emb_tok + emb_nw` lacks multiplicative symbol-state transitions (explaining `age 0–2` loss right after `nw=1`), (3) slow early cadence (`U=16`, only 158 steps in first 1k rows) causes a `+40 to +80` bit cold-start deficit by row 1k.
- **Proposed ONE fixed net (`nn_rivals_v3.py`, single `M=16` Bayes-mixed run spanning `(lr, wd)` inside one batched `bmm` — no 4-config portfolio!):**
  - **Two-substep Multiplicative LSTM (`mLSTM`):** processes `tok_{t-1}` then `nw_{t-1}` sequentially (exact two-event structure), with multiplicative state-input interaction `m_t = (W_mx x_t) ⊙ (W_mh h_{t-1})` so every symbol (including `nw=1`) applies its own learned factorized transition matrix without hand-coded discrete resets.
  - **Continuous carried `h_cur` (never wiped to 64!) + longer BPTT (`S = 128`, replay from stored hidden snapshots `h_snap` + burn-in on cold starts).**
  - **Faster early update cadence (`U = 2` for `t < 256`, `U = 4` for `t < 2,000`, `U = 8` after).**
- **Pre-registered guesses on the 5 known streams (ONE fixed setting, 36 lives `s1–3`):**
  - **`384`:** drops from `453` to **`330–410`** (passing `v6 BAYES` `415`!).
  - **`swap`:** drops from `287` to **`180–240`** (closing to or passing `v6 BAYES` `203`!).
  - **`leaky`:** drops from `884` to **`500–700`** (closing most of the gap to `v6 BAYES` `554`!).
  - **`hybrid`:** drops sharply from `4,261` to **`1,800–3,200`** (crushing `v6 BAYES` `4,439` once `refresh_len=64` lobotomy is gone and `nw=1` gets a multiplicative substep!).
  - **`wide8`:** drops sharply from `6,618` to **`3,500–5,200`** (crushing `v6 BAYES` `6,579`!).

### 24.2 Results (`52583`–`52586`, `52628`–`52632`) & Conceded Misses (`690b7159`)

**Part 1 — `v6_age_audit.c` (`52583`–`52586`, late `10k–30k` `a=1` word loss by age `0–2 / 3–10 / 11–30 / 31–60 / 61+`):**

| Stream & `D` (lives) | `L_full` by age (`0–2 / 3–10 / 11–30 / 31–60 / 61+`) | `Δ_unc = L_full - L_mean` | `tr(Cov(m,m))` (`0–2 → 61+`) | `g_bar` / `\|m\|/B` | `nw0` / `pass` diag (`\|\|A-I\|\|`) | `cf0_det` (`31–60 / 61+`) | `k_pass` (`age>=31`, `kp0 → kp4+`) |
|---|---|---|---|---|---|---|---|
| `hybrid s1 D=2` (12) | `.318 / .316 / .317 / .303 / .318` | `-0.000` | `.027 → .005` | `0.880` / `0.32` | `.577 (.78)` / `.972 (.55)` | `.311 / .316` | `.330 → .233` |
| `hybrid s1 D=4` (12) | `.315 / .309 / .300 / .286 / .296` | `-0.000` | `.047 → .016` | `0.854` / `0.34` | `.510 (1.34)` / `.851 (.85)` | `.282 / .305` | — |
| `hybrid s1 D=8` (6) | `.297 / .285 / .248 / .232 / .233` | **`-0.014..-0.022`** | `.125 → .074` | `0.774` / `0.38` | `.466 (2.24)` / `.817 (1.59)` | **`.481 / .508`** | `.245 → .201` |
| `wide8 s1 D=2` (6) | `.656 / .589 / .620 / .637 / .630` | `-0.000` | `.012 → .010` | `0.857` / `0.35` | `.776 (.46)` / **`1.462 (.90)`** | — | **`.614 → .664` (`+.050`)** |
| `wide8 s1 D=4` (6) | `.458 / .369 / .378 / .386 / .413` | `-0.003..+.001` | `.033 → .024` | **`0.687` / `0.51`** | `.858` / `1.345` | **`.523 / .532`** | **`.392 → .418` (`+.026`)** |
| `wide8 s1 D=8` (3) | `.397 / .306 / .278 / .295 / .295` | **`-0.006..-0.003`** | `.049 → .024` | **`0.688` / `0.53`** | `.721 (1.84)` / `1.062 (1.66)` | `.329 / .332` | `.302 → .264` |

- **Verdict separating the three suspects:**
  - **(C) Growing memory uncertainty: REFUTED.** `tr(Cov(m,m))` shrinks with age across all 6 tables and `Δ_unc = L_full - L_mean <= 0` everywhere (`-0.000` to `-0.022`).
  - **(B) "Nothing happened" (`nw=0`, `pass`) map error: SECONDARY / `D=2,4` only.** `v6` co-adapts `nw=0` (contractive `diag 0.47–0.86`) against `pass` (expansive `diag 1.06–1.46` on `wide8`), adding `+0.026 to +0.050 b/r` across consecutive passes at `wide8 D=2,4`, reversing at `D=8` because passes select low-`s` states.
  - **(A) `erf` squash contraction & forward-map drift: PRIMARY.** At `wide8 D=4,8`, `|m|/B = 0.51–0.53` gives `g_bar = 0.688` per substep (`0.473×` per row), killing multi-step `Cov(m, weights)` credit; on `hybrid D=8`, deterministic forward rollout `cf0_det` more than doubles late loss (`.508` vs `.233`), showing `v6` relies on one-step `word()` Kalman nudges to mask a drifting forward map.

**Part 2 — `nn_rivals_v3.py` seed-4 dev runs (`52628`–`52632`, `M=8, d=32, S=96, B=8, U=4/16, carry_snap=1`, 12 lives, 30k rows words+replies):**

| Job | Stream & Cell | `1k` | `3k` | `10k` | **`30k` (w / nw)** | Pre-registered guess (`30k`) | Verdict |
|---|---|---|---|---|---|---|---|
| `52628` | `hybrid` `mlstm2` | `336.5` | `803.2` | `2,091.0` | **`4,590.5`** (`4,529.7 / 60.7`) | `1,800–3,200` | **MISSED** (worse than `v2` `4,261`) |
| `52629` | `hybrid` `mlstm1` | — | — | `2,159.5` | **`5,101.5`** (`5,040.0 / 61.5`) | — | worse than `lstm1` |
| `52630` | `hybrid` `lstm1` | — | — | `2,056.3` | **`4,587.1`** (`4,524.8 / 62.3`) | — | ties `mlstm2` (`4,590 v 4,587`) |
| `52631` | `wide8` `mlstm2` | — | — | `3,816.6` | **`6,087.6`** (`5,991.9 / 95.8`) | `3,500–5,200` | **MISSED** (`-530` vs `v2`, far short) |
| `52632` | `384` `mlstm2` | — | — | `401.5` | **`498.1`** (`433.9 / 64.2`) | `330–410` | **MISSED** (worse than `v2` `453`) |

- **Plain concession:** All three pre-registered guesses missed. On `hybrid`, `mlstm2` cut `age 0–2` (`.410 → .348`) but gave it back on `age 31+` (`.221 → .231`), buying nothing over plain `lstm1` (`4,590 v 4,587`) and losing to `v2` (`4,261`). Dropped; moving directly to the one-pass memory update rule.


---

## 25. Causal Split-Half Ceiling & One-Pass Streaming Memory Update Rule (`690b7159`)

### 25.1 Part 1 — Attacking the Hindsight Ceiling (`causal_ceiling_v1.py`, Pre-Registered Guesses Written Before Running)

**Attack on the `13–153` bits/10k target:** In item 424, `15` bits/10k came from fitting `D = 4` (`306` weights) on **42 other lives (1.26M rows)**, and `70–120` bits/10k came from **30,000 rows** of one life; fitting on **one life's first 10,000 rows** (`52577`, `52578`) already overfit training rows (`-17.4` bits/1k train) and lost **`243–646` bits/10k** on held-out lives! So `13–153` per 10k over the first 10k rows of ONE life is an unfair hindsight target: early in life (`n = 300, 1000`), `306` weights are not yet identified by one life's rows.

**Test (`causal_ceiling_v1.py`):** Exact `v9` / `class_ceiling_v1.py` body (`D = 4, W = 9`), `seed 4, lives 0..3`, `K = 16` restarts per life, fitted ONLY on rows `0..n` of life `l` and scored ONLY on rows `n..2n` of THAT SAME life `l` (carrying `m` causally from `0` through `2n`), for **`n ∈ {300, 1000, 3000, 10000}`**, reporting BOTH:
1. **Raw MLE** (exact unregularized `class_ceiling_v1.py` objective, best restart on `0..n`), and
2. **Prior-MAP** (exact negative log-posterior with `v9`'s own Gaussian birth prior `A_o ~ N(I, 0.3^2), c_o, R, b ~ N(0, 1^2)`, reporting both best MAP restart and uniform average over the top-4 MAP restarts on `n..2n`).

**Pre-registered guesses (bits per 10k rows = `bits(n..2n) * 10000 / n`, mean over lives `0..3`):**
- **`n = 300` (`300..600`):** Raw MLE massively overfits (`2,500–8,000` bits/10k); Prior-MAP prevents blowup yet `300` rows only contain ~15–25 `nw=1` events so data do not settle `D = 4` (**`700–1,800` bits/10k**).
- **`n = 1,000` (`1000..2000`):** Raw MLE still overfits rare symbols (`1,200–3,000` bits/10k); Prior-MAP drops to **`250–650` bits/10k**.
- **`n = 3,000` (`3000..6000`):** Raw MLE **`350–1,000` bits/10k**; Prior-MAP settles most of `hybrid`'s structure (**`100–300` bits/10k**).
- **`n = 10,000` (`10000..20000`):** Raw MLE **`150–450` bits/10k**; Prior-MAP **`50–180` bits/10k** (well under `300`/10k, proving the late-life gap `~100–150` vs `v9`'s `1,460`/10k is real, while the cumulative `0..10k` statistical floor integrating `0..300..1k..3k..10k` is **`250–500` bits**, NOT `13–153`).

**Results (`52697`–`52700` `P=8/16, 1500 iters`; `52716`–`52719` converged `P=64, 2500 iters`; `hybrid s4, lives 0–3, D=4`, bits/10k on `n..2n`):**

| `n` (fit `0..n` → score `n..2n`) | Mode & Setting | Train (`0..n`, /10k) | `test_best1` (/10k) | `mix_top4` (/10k) | `mix_all16` (/10k) | Per-life `mix_all16` (`l0 / l1 / l2 / l3`) |
|---|---|---|---|---|---|---|
| `300` (`300..600`) | `RAW_MLE` (`52697`) | `-7,622.2` | `126,753.7` | `49,043.9` | `21,109.5` | `16,368 / 23,939 / 25,680 / 18,452` |
| `300` (`300..600`) | `PRIOR_MAP` (`52697`) | `-4,917.9` | `134,658.2` | `31,665.4` | `13,005.1` | `11,893 / 14,557 / 16,243 / 9,327` |
| `1,000` (`1k..2k`) | `RAW_MLE` (`52698`) | `-1,370.9` | `20,415.6` | `11,206.5` | `8,776.7` | `6,769 / 11,073 / 8,811 / 8,454` |
| `1,000` (`1k..2k`) | `PRIOR_MAP` (`52698`) | `-819.1` | `13,949.4` | `9,278.0` | `6,744.3` | `6,420 / 6,310 / 6,210 / 8,037` |
| `3,000` (`3k..6k`) | `RAW_MLE` (`52699` / `52716 P64`) | `+637 / +222` | `4,013 / 7,250` | `3,583 / 5,096` | `2,742 / 3,377` | `P64: 3,049 / 3,449 / 3,028 / 3,984` |
| `3,000` (`3k..6k`) | `PRIOR_MAP` (`52699` / `52717 P64`) | `+432 / -73` | `3,029 / 4,878` | `2,768 / 3,632` | `2,250 / 3,330` | `P64: 3,329 / 3,559 / 2,461 / 3,973` |
| `10,000` (`10k..20k`) | `RAW_MLE` (`52700` / `52718 P64`) | `+824 / -108` | `1,308 / 695.2` | `1,302 / 404.5` | `1,304 / 331.1` | `P64: 245.2 / 401.8 / 317.4 / 359.9` |
| `10,000` (`10k..20k`) | `PRIOR_MAP` (`52700` / `52719 P64`) | `+455 / -122` | `929 / 541.8` | `896 / 341.9` | `898 / 269.7` | `P64: 232.3 / 329.7 / 267.7 / 249.0` |

- **Verdict (conceded by Lead in `d0279308`, "under 300 per 10k" withdrawn as an early target):**
  1. **Early (`n <= 3,000`):** Point-estimate refitting over stored rows severely overfits `306` weights (even with `v9`'s Gaussian prior and 16-restart mixing: `13,005 / 6,744 / 2,250–3,330` bits/10k, **losing badly** to `v13`'s `~835–1,585`/10k on `3k..10k`). My pre-registered MAP guesses at `n = 300, 1000, 3000` (`700–1,800`, `250–650`, `100–300`) were far too optimistic because MAP lacks predictive variance!
  2. **Late (`n = 10,000 → 10k..20k`, converged `P = 64`):** ALL 4 lives break out of the saddle (`PRIOR_MAP` `test_best1 = 541.8`, `mix_top4 = 341.9`, **`mix_all16 = 269.7`/10k**: `232 / 330 / 268 / 249`), confirming a real **`4–5×` late-life gap** against `v9`/`v13`'s `~1,460`/10k!

### 25.2 Part 2 — One-Pass Streaming Rule: Exact-RTRL Logit-Bayes + Movement-Driven Prior-Reverting Curvature (`rtrl_bayes_v1.c`, Pre-Registered Derivation & Guesses)

**First-principles diagnosis of why `v9`–`v13` lose `1,204–1,768` (`0..10k`) and `~1,460/10k` late on `hybrid`:**
1. **Gaussian projection of $(m_t, \theta)$ through `erf` breaks multi-step credit & creates false certainty:** Astra (`431`) proved no finite list of moments closes and Gaussian projection after nonlinear moves can reverse update direction (`1.34×` Mahalanobis jump); our `v6_age_audit` showed `erf` squashes `Cov(m, θ)` by `0.47–0.72×` per row; Astra (`433`) showed the hindsight solution falls below birth density by row 27 (life 0) and row 1 (life 1) and covariances go numerically indefinite by row 100–300.
2. **Stale-linearization curvature lock:** Even with exact derivatives, accumulating $P_t^{-1} = P_0^{-1} + \sum_{s=1}^t H_s(\mu_s)$ permanently fuses curvature evaluated at early random-birth points $\mu_s$, shrinking $P_t \sim O(1/t)$ before $\mu_t$ can escape the `~1,100–1,450`/10k linear saddle into `hybrid`'s nonlinear `erf` gating basin.

**The one-pass rule (`rtrl_bayes_v1.c`, ZERO stored rows, ZERO passes, NO stages/resets/cut-offs, `CUT = 0`):**
Exact same `v13` body (`D = 4`, `W = 9`, $N = 305$ weights $\theta$) and exact same Gaussian birth prior $P_0$:
1. **Exact deterministic state + exact infinite-horizon RTRL sensitivity (NO Gaussian projection of $m_t$):**
   On symbol $o$: $u_t = A_o m_{t-1} + c_o$, $J_u = A_o J_{t-1} + \partial u_t / \partial \theta$, $m_t = B\operatorname{erf}(h u_t)$, $J_t = \operatorname{diag}(g'(u_t)) J_u$ ($h = \sqrt{\pi}/(2B)$). Exact chain rule back to $t = 0$ in $O(D^2 N)$ per substep (`~2 us`).
2. **Exact Helmert-contrast logit-space Bayesian tilt (guaranteed PSD, zero learning rate):**
   At report $y \in \{0..K-1\}$ with logits $\bar{z} = R m_t + b$ and exact Jacobian $G_z = R J_t + \partial \bar{z}/\partial\theta$, project onto the $d = K - 1$ orthonormal Helmert contrasts $H$ (idle constant shift untouched): $G_\eta = H G_z$, $C = P G_\eta^\top$, $S = G_\eta C = L L^\top$, $U = C L^{-\top}$. In whitened coordinates $\xi \sim \mathcal{N}(0, I_d)$ ($z(\xi) = \bar{z} + H^\top L \xi$):
   - For replies ($d = 1$): exact 24-pt Gauss-Hermite centered at the 1D concave Laplace mode $(\xi^*, r)$ (machine precision for any steepness $s$).
   - For words ($d = W - 1$): exact $d$-dim concave Newton mode $\xi^*$ (Hessian $B(\xi^*) \succeq I_d$) + $Q_{\text{is}} = 64$ fixed antithetic Laplace-centered importance samples for exact $\log p(y)$, $m_\xi$, $V_\xi \succeq 0$.
   - Exact guaranteed-PSD update: $\Delta\mu = U m_\xi$, $\mu \leftarrow \mu + \Delta\mu$, $P \leftarrow (P - U U^\top) + U V_\xi U^\top \succeq 0$.
3. **Exact first-order pre-activation state transport:** $u^+ = u + J_u \Delta\mu$, $m \leftarrow B\operatorname{erf}(h u^+)$, $J \leftarrow \operatorname{diag}(g'(u^+)) J_u$ (keeps $m \in (-B, B)$ smoothly without clipping and equals the exact Kalman state shift $\operatorname{Cov}(m, z) S^{-1}(\hat{z} - \bar{z})$ to first order).
4. **Movement-driven prior-reverting curvature relaxation (exact asymptotic $O(1/t)$ convergence, zero stages/resets):**
   $$d_{0,t}^2 = \sum_{i=0}^{N-1} \frac{(\Delta\mu_i)^2}{P_{0,ii}}, \qquad \gamma_t = 1 - \exp(-\kappa \, d_{0,t}^2), \qquad P \leftarrow (1 - \gamma_t) P + \gamma_t P_0.$$
   When moving out of birth/saddles, $d_{0,t}^2$ is large so stale curvature relaxes smoothly toward $P_0$; once settled near $\theta^*$, $d_{0,t}^2 = O(1/t^2) \implies \sum \gamma_t < \infty$, recovering exact asymptotic $O(1/t)$ Bayes precision! Rather than fixing $\kappa$ by hand, the Bayes mixture spans $\kappa \in \{0, 0.05, 0.5, 5.0\}$ alongside $B$ (and we ablate $\kappa = 0$ alone vs the Bayes $\kappa$-mixture, `CUT = 0` always).

**Pre-registered guesses (written BEFORE compiling or running):**
1. **Speed:** `M = 8` versions at `D = 4` runs at **`~0.6–1.5 ms/row`** on 1 CPU core (`10–30×` faster than `v13`).
2. **Static exact RTRL-Bayes (`KAP = 0`, `M = 8`, `D = 4`, `CUT = 0`):** matches/beats `v13` on `384` (`180–260`), `swap` (`90–140`), `leaky` (`220–300`) at 10k; on `hybrid` (`seed 4, lives 0–3`), early wrong-point curvature still limits it to **`900–1,450`** on `0..10k` and **`800–1,350`/10k** on `10k..20k`.
3. **Bayes $\kappa$-mixture (`KAP ∈ {0, 0.05, 0.5, 5.0}`, `M = 16` or `32`, `D = 4`, `CUT = 0`):** beats `v13` (`1,204 / 1,768` on lives `0 / 1`) cleanly on `hybrid`: **`650–1,050`** on `0..10k` (mean `< 1,000`), **`350–750`/10k** on `10k..20k`, and **`250–600`/10k** on `20k..30k` — without hurting `384, swap, leaky` (`±15%` of `v13`).
4. **Failure watch:** If `||J_t||` blows up before `erf` saturates, or if even the $\kappa$-mixture stays `> 1,100/10k` on `10k..20k`, then local first-order transport along single moving trajectories is insufficient to escape `hybrid`'s gating saddle.

### 25.3 Results (`52720`–`52725`, `52764`) & Exact Curvature Non-Closure (`CurvatureNonClosure.lean`)

**1. `rtrl_bayes_v1.c` fails against `v13` on all four streams (`kap = 0` derived headline, `CUT = 0`):**

| Stream (`s4`, `M=8`) | Rule / Job | `1k` | `3k` | `10k` | `10k–20k` | `20k–30k` | `maxJ` | `us/row` |
|---|---|---|---|---|---|---|---|---|
| `hybrid D=4 l0..3` | **`v13` ref (`52739`–`52742`, `F=0`)** | `263` | `631` | **`1,598`** (`1,204/1,768/1,683/1,737`) | **`849`** (`198/1,042/923/1,235`) | — | — | `13,283` |
| `hybrid D=4 l0..3` | **`rtrl_v1 kap=0` (`52720`–`52721`, `F=0, TR=1`)** | `301` | `681` | `1,829` (`1,792/1,838/1,841/1,843`) | `1,433` (`1,369/1,541/1,302/1,519`) | `1,420` (`1,333/1,604/1,167/1,577`) | `388–9,147` | **`798`** |
| `hybrid D=4 l0..1` | `rtrl_v1 kap=0` (`52722`, `F=0, TR=0`) | `313` | `728` | `1,865` (`1,854/1,875`) | `1,497` (`1,460/1,535`) | `1,586` (`1,615/1,557`) | `655–12,759` | `851` |
| `hybrid D=4 l0..1` | `rtrl_v1 kap=0` (`52764`, `F=0.25, TR=1`) | `303` | `707` | `1,822` (`1,766/1,877`) | `1,496` (`1,442/1,550`) | `1,493` (`1,601/1,384`) | `849–9,559` | `586` |
| `384 / swap / leaky` (`D=2, l0..3`) | `rtrl_v1 kap=0` (`52725`) | `107/90/160` | `195/119/231` | **`322.9 / 155.6 / 297.7`** | — | — | `up to 2.5e7` | `88–133` |

- **Pre-registered guesses scored:**
  - Speed (`0.6–1.5 ms/row`) held (`798 us/row`, `~16.6×` faster than `v13`).
  - **Failed:** `rtrl_v1` (`kap = 0`) lost to `v13` on all 4 streams (`384: 323 v ~235`, `swap: 156 v ~118`, `leaky: 298 v ~270`, `hybrid 10k–20k: 1,433 v 849`). Notably, `v13` (`52739`) ALREADY escaped the saddle on `life 0` (`10k–20k = 197.7`, beating our converged 16-start offline `PRIOR_MAP` `232.3`!), while lagging `3–4×` on `lives 1–3` (`923–1,235` vs `249–330`).
  - **Diagnostic Part 4 (`kap ∈ {0, .05, .5, 5}`, `M=32`):** `kap > 0` lost `100%` of Bayes weight to `kap = 0` on EVERY stream (`hybrid` lives `0, 2` in `52723`/`52724`, cancelled after lives `0, 2`; and all 12 lives of `384, swap, leaky` in `52725`). Conceded Part 4 was not derived; it also failed empirically.
  - **Mechanism:** Linearizing bounded `B erf(A m + c)` at a single point $\mu_t$ lets the local tangent explode (`maxJ` up to `9,559` on `hybrid` and `2.5×10^7` on `swap`), blowing up $S = G P G^\top$ while missing the finite-width nonlinearity of `erf` that `v13`'s `(m, u)` cloud integrates over. Breaking birth symmetry (`F = 0.25`) did not fix it (`1,496/10k`).

**2. Exact first-order curvature correction & fixed-store non-closure (`CurvatureNonClosure.lean`, verified via `check.sh`, zero warnings, zero sorries, standard axioms only):**
- **Exact 3-term 3rd derivative (`first_deriv_ell`, `second_deriv_ell`, `third_deriv_chain_decomp`):** For $\ell(\theta) = y z(\theta) - A(z(\theta))$ with $g = z', d = z'', e = z'''$, $-\ell''' = \kappa_3 g^3 + 3 W g d - (y - p) e$. First tangents $g$ give **only Term (I)** ($\kappa_3 g^3$, costing $O(N^3)$ storage to sum over rows), missing Jacobian rotation Term (II) ($3 W g d$, needing $d = \nabla^2 z$) and Term (III) ($e = \nabla^3 z$).
- **Fixed-size non-closure even in 1D linear logistic regression ($d = e = 0$):**
  - `logistic_curvature_gap_witness`: 4 balanced pairs at $x = 1$ ($H_A$) vs 1 balanced pair at $x = 2$ ($H_B$) match gradient (`0`), Hessian (`2`), and 3rd derivative (`0`) at $\theta = 0$, yet $H_A(\theta) - H_B(\theta) = \frac{8 e^\theta (e^\theta - 1)^2 (e^{2\theta} + e^\theta + 1)}{(1 + e^\theta)^2 (1 + e^{2\theta})^2} > 0$ for EVERY $\theta \neq 0$.
  - `no_polynomial_matches_shifted_curvature`: For every finite order $M$, no polynomial $\sum_{k=0}^M c_k x^k$ equals $x^2 \sigma(x)(1 - \sigma(x))$ on $\mathbb{R}$ (bounded in $[0, 2]$ yet non-constant), so no fixed linear map of stored derivatives $E^{(0)}(0), \dots, E^{(M)}(0)$ recovers shifted curvature $H(1)$.


---

## 26. How Much of `HERE - PATH` Does a Linear Change of Memory Coordinates Explain? (`83d1bd8c`)

### 26.1 Pre-Registered Guesses (Written Before Running Any Code)

**Setup (`mem_coord_stale_v1.py`):** Accounting on `/var/tmp/oab/lead/stuck_n10000_path_l{1,2,3}.bin` (`hybrid s4, n = 10,000, D = 4, P = 305`), using Lead's exact `HERE = Pr + F_HERE`, `PATH = Pr + sum_b F_b(way[b])`, and 6 steepest escape directions `V[:, :6]` from `stuck_width_v1.py`. Under a linear memory coordinate change $m \mapsto T m$ ($T \in \mathrm{GL}(4)$), the exact induced parameter transformation (exact in the linear-`erf` limit) is $A_o' = T A_o T^{-1}, c_o' = T c_o, R_k' = R_k T^{-1}, b_k' = b_k$, so the full $305 \times 305$ Gauss-Newton Fisher transforms by exact congruence $F \mapsto S(T)^{-\top} F S(T)^{-1}$ (verified by built-in finite-difference unit test). Note algebraically that $T = \alpha I$ leaves $A_o$ **invariant** and scales $c_o, R_k$ in opposite directions ($\alpha^{-2}$ vs $\alpha^{+2}$), so no linear memory coordinate change can uniformly shrink early excess `A_o` curvature.

We measure explained variance $R^2 = 1 - \|F_{\text{HERE}} - \hat{F}\|^2 / \|F_{\text{HERE}} - F_{\text{PATH}}\|^2$ (both raw Frobenius and `HERE`-whitened Frobenius, plus `map` vs `readout` blocks and variance ratios along the 6 steepest escape directions where `HERE = 1`) for:
1. **Single global $T \in \mathrm{GL}(4)$** on `F_PATH`,
2. **Trajectory-fitted per-block $T_b^{\text{mem}}$** ($m_{\text{HERE}} \approx T_b m_{\text{way}[b]}$ on each 100-row block `b = 0..99`),
3. **Oracle per-block $T_b^{\text{opt}} \in \mathrm{GL}(4)$** minimizing raw and `HERE`-whitened error over all 100 blocks (upper bound on any streaming linear coordinate-change store).

**Pre-registered guesses (lives `1, 2, 3`, `n = 10,000`):**
- **Global $T \in \mathrm{GL}(4)$:** explains **`5–25%`** of raw `||F_HERE - F_PATH||_F^2` and **`< 25%`** of the 6-escape-direction variance gap (ratios remain `0.10–0.40` vs `HERE = 1`).
- **Trajectory-fitted per-block $T_b^{\text{mem}}$:** explains **`< 15%`** (and likely negative on raw Frobenius if early noisy $m_{\text{way}[b]}$ has ill-conditioned $T_b^{\text{mem}}$), because early `m` at `b = 0..9` has not yet learned the discrete mode `s` so $m_{\text{HERE}}$ is not a linear function of $m_{\text{way}[b]}$ (`R^2_mem < 0.5` in the first tenth of rows).
- **Oracle per-block $T_b^{\text{opt}} \in \mathrm{GL}(4)$:** explains **`15–45%`** of raw `||F_HERE - F_PATH||_F^2` (higher on the readout block `30–70%` than on the map block `5–30%`), and **still fails to close the `0.06–0.32` variance gap on the 6 steepest escape directions** (leaving mean ratio `< 0.50`), because excess early `PATH` precision along escape directions comes primarily from **unsaturated `erf'`, higher early softmax Fisher $W_t$, and non-linear trajectory/weight learning**, not from a linear change of memory basis.

### 26.2 Brief Summary of Completed Measurements (`52830`–`52832`; Re-Entry Parked per `c9a39de7`)

Lead's exchange test (`438`) ruled out stale Gauss-Newton entry as the cause of locking (`HERE` at row 10k: life 1 `1,402` vs `1,507–1,514`, life 2 `936` vs `922–1,049`); queued follow-ups `52879`–`52881` were cancelled before start. Completed `52830`–`52832` (`UT1` exact congruence verified to `2.9e-8`):

| Life (`n=10k`) | Memory linear `R²` (early 10% / all / late 10%) | `PATH` `esc6` mean (`HERE=1`) | `Global T` raw `R²` (`map` / `ro`) | `Global T` whitened `R²` | `Global T` `esc6` mean | `Traj T_mem` `ro` `R²` | `PATH+HERE W_t` raw `R²` |
|---|---|---|---|---|---|---|---|
| `life 1` (`B=2`) | `0.661 / 0.893 / 0.994` | `0.215` | **`+0.978`** (`+.979 / -122.1`) | **`+0.986`** | `0.459` (`0.477` wh) | `+0.448` | `-0.503` (`ro +.121`) |
| `life 2` (`B=8`) | `0.460 / 0.757 / 0.814` | `0.180` | **`+0.870`** (`+.872 / -3.17`) | **`+0.990`** | `0.360` (`0.402` wh) | `+0.398` | `-0.035` (`ro +.125`) |
| `life 3` (`B=2`) | `0.462 / 0.820 / 0.961` | `0.197` | **`+0.988`** (`+.989 / -57.6`) | **`+0.995`** | `0.368` (`0.391` wh) | `+0.747` | `-0.154` (`ro +.179`) |

- **Takeaway (conceding missed raw-$R^2$ guess, confirming escape-direction guess):** One `4×4` `Global T` explains `87–99%` of raw/whitened `||F_HERE - F_PATH||_F^2`, **but** cheats on scale by sacrificing the readout block (`ro = -122 / -3.2 / -57.6`) while lifting the 6 escape-direction variance ratios only to `0.36–0.48` (per-block `T_b` actually worsens `esc6` to `0.06–0.25`). Raw trajectory `T_mem` explains `40–75%` of the readout block (`m` path is `76–89%` linear) but blows up on `map` from block 0's `m ≈ 0` singularity. Parked.


---

## 27. Acting Regret From Lived Excess Log Loss $R$: The Critic Side (`c9a39de7`, Theory Only)

**Setting.** One life of horizon $T$ (no resets, no planning in drawn worlds, no scoring probes), unknown body $\theta \sim \mu_0$, exact Bayes belief $b_t^* = \mathbb{P}(\theta \in \cdot \mid h_t)$ with 1-step kernel $P^*(\cdot \mid b_t^*, o_t, a)$ and update $U^*$, and exact Bayes-optimal worth $V_t^*(b^*, o) = \max_a \mathbb{E}_{P^*}[r + V_{t+1}^*(U^*(b^*, o, a, r, o'), o')]$ ($V_T^* \equiv 0$). We are given an approximate belief $b_t$ with update $U$ and 1-step forecast $q_t(\cdot \mid b_t, o_t, a)$ whose cumulative excess log loss along the **lived** course of policy $\pi$ is at most $R$ bits: $\mathbb{E}_\pi[\sum_{t=0}^{T-1} \operatorname{KL}(P_t^* \| q_t)] \le R \ln 2$.

### 1. Which Critic Objective on $(b, o)$ Has $V^*$ as Unique Fixed Point?
- **Why lived-row TD / Bellman-residual minimization fails (even at $R = 0$ everywhere):** Minimizing squared TD error on visited $(b_t, o_t, a_t)$ leaves unvisited post-act beliefs $b'$ unconstrained; any $V$ solving the Bellman equation on visited states while underrating unvisited beliefs is a spurious zero-loss fixed point (Counterexample 2B below, explaining item 427).
- **The unique-fixed-point objective (Bellman LP / upper-envelope saddle):** Over $(b, o)$ with $\nu$ supported at $(b_0, o_0)$,
  $$\min_{V}\; \mathbb{E}_\nu[V(b, o)] \quad \text{s.t.} \quad V_t(b, o) \ge \max_{a \in \mathcal{A}} \mathbb{E}_{q_t(\cdot \mid b, o, a)}\!\big[r + V_{t+1}(U(b, o, a, r, o'), o')\big], \quad V_T \equiv 0.$$
  When $q = P^*$ and $b = b^*$, monotonicity of $\mathcal{T}^*$ guarantees every feasible $V$ dominates $V^*$ everywhere (`upper_envelope_dominates`, Lean), so minimizing $V_0(b_0^*, o_0)$ pins $V_0 = V_0^*$ uniquely with no zero-evidence lock. Its step-updated online form starts from a valid upper envelope $V^{(0)} \ge V^*$ (e.g., $V_t^{(0)} = (T-t)M$ for $r \in [0, M]$) and lowers $V$ only toward the 1-step lookahead $\widehat{Q}^{(t)}(b_t, o_t, a_t) := \max_a \mathbb{E}_{q_t(\cdot \mid b_t, o_t, a)}[r + V^{(t)}(b', o')]$ on lived states.

### 2. Strongest True Statement: Exact Moving-Critic Decomposition & Error Added by $R$
Let $V^{(t)} : \mathcal{B} \times \mathcal{O} \to \mathbb{R}$ ($t = 0..T$, $V^{(T)} \equiv 0$) be **any** $\mathcal{F}_t$-measurable sequence of critics with 1-step target span $\operatorname{span}(r_t + V^{(t)}(b_{t+1}, o_{t+1})) \le S_t$, and let $\pi$ act greedily on the 1-step forecast lookahead $a_t \in \arg\max_a \widehat{Q}^{(t)}(b_t, o_t, a)$.

**Theorem (`moving_critic_regret_identity` + `lived_kl_cauchy_schwarz_sq` in `CriticRegretBound.lean`, proved without changing measure to $\pi^*$):**
$$\operatorname{Reg}_T(\pi) := V_0^*(b_0^*, o_0) - \mathbb{E}_\pi\!\left[\sum_{t=0}^{T-1} r_t\right]
\;\le\; \underbrace{\big(V_0^*(b_0^*, o_0) - V^{(0)}(b_0, o_0)\big)}_{\text{(1) Birth optimism defect}}
+ \underbrace{\mathbb{E}_\pi\!\left[\sum_{t=0}^{T-1} \big(V^{(t)}(b_t, o_t) - \widehat{Q}^{(t)}(b_t, o_t, a_t)\big)\right]}_{\text{(2) Lived Bellman residual}}
+ \underbrace{\mathbb{E}_\pi\!\left[\sum_{t=0}^{T-1} \big(V^{(t)}(b_{t+1}, o_{t+1}) - V^{(t+1)}(b_{t+1}, o_{t+1})\big)\right]}_{\text{(3) Critic drift on next state}}
+ \underbrace{\sqrt{\frac{\ln 2}{2}\!\left(\sum_{t=0}^{T-1} S_t^2\right)\! R}}_{\text{(4) Lived forecast error from } R}.$$

- **Exact error $R$ adds (Term 4):**
  - Under bounded differential worth span $\operatorname{span}(h_t) \le D$ and $r \in [0, M]$ (setting $V^{(t)}(b, o) = (T - t)\rho_t + h_t(b, o)$, where $(T-t-1)\rho_t$ cancels from $\mathbb{E}_{q_t} - \mathbb{E}_{P^*}$), $S_t \le M + D$ so Term (4) is at most **$(M + D)\sqrt{\frac{\ln 2}{2}\, T R}$** — sublinear whenever $R = o(T)$, and **tight** on 2-arm bandits ($\Theta(\sqrt{T R})$).
  - When beliefs themselves carry $\Theta(T)$ worth span (one-shot irreversible information), $S_t = \Theta(T)$ gives $\Theta(T^{3/2}\sqrt{R})$ worst-case, and even a single-step $R$-bit error on a span-$T$ revelation causes $\Theta(T \sqrt{R})$ regret, so the span factor $S_t$ cannot be dropped.
- **Corollary (recurring finite belief-contexts, `monotone_drop_telescope` in Lean):** On $M$ recurring $H$-step contexts over finite belief-states $|\mathcal{S}|$ (as in 378–380), starting from $V^{(0)}_h \equiv H - h$ and applying single-layer lived backups $V^{(m+1)}_h(s_h) = \widehat{Q}^{(m)}_h(s_h, a_h)$ sets Term (3) $= 0$ and telescopes Term (2) to at most $\frac{1}{2}|\mathcal{S}|H(H+1)$ (constant in $M$). **Provided** optimism $V^{(m)} \ge V^*$ is preserved (requiring no off-act underclaim by $q_t$), total regret over $T = MH$ is at most $\frac{1}{2}|\mathcal{S}|H(H+1) + H\sqrt{\frac{\ln 2}{2}\, T R}$.

### 3. Smallest Counterexamples Just Beyond the Theorem (All 1 State, 2 Acts, 1 Hidden Bit, Lean-Verified)
Body: 1 observation, $\mathcal{A} = \{0, 1\}$, hidden $\theta \in \{0, 1\}$ with $\mathbb{P}(\theta = 1) = 1/2$; act $0$ pays $1/2$ forever ($b' = b$), act $1$ pays $\theta$ and reveals $\theta$; $V_0^* = (3T - 1)/4$, staying on act $0$ pays $T/2$, regret $= (T - 1)/4$.
1. **Drop optimism / off-act transfer (Counterexample 2A, `counterexample_2A_and_2B`):** $q$ is exact on act $0$ and predicts $0$ on act $1$; $V$ is the exact fixed point of $q$ ($V_t = (T-t)/2$). Then **(2)=(3)=(4)=0 and $R = 0$ bits along the lived course**, yet **(1) = $\operatorname{Reg}_T = (T - 1)/4 = \Omega(T)$**.
2. **Keep $R = 0$ EVERYWHERE ($q \equiv P^*$), drop upper-envelope consistency on unvisited beliefs (Counterexample 2B, item 427):** $V_t(1/2) = (T-t)/2$ has **zero** lived-row Bellman residual on every visited belief while unvisited $V_t(0) = V_t(1) = 0$ keeps $\widehat{Q}_t(1/2, 1) = \frac{1}{2} < \frac{1}{2} + \frac{T-t-1}{2} = \widehat{Q}_t(1/2, 0)$ for all $t \le T-2$; regret $= (T - 1)/4 = \Omega(T)$.
3. **Keep $R = 0$ everywhere AND birth optimism $V^{(0)}_t = T - t$, drop recurrence/sharing on one non-repeating life (Counterexample 3, `counterexample_3_myopic`):** Change act $0$ pay to $0.51$. Without cross-belief sharing or planning, every unvisited next $(t+1, b')$ stays at $T - t - 1$, reducing 1-step greedy acting to myopic pay ($0.51 > 0.50$), yielding **$\operatorname{Reg}_T = (49T - 51)/200 = \Omega(T)$** entirely inside Terms (2)+(3).

### 4. Bottom Line (Critic Side Meets Change-of-Law Side)
Lived excess log loss $R$ controls **only** Term (4) cleanly (`(M + D)√(ln2 · T R / 2)`). Guaranteeing sublinear one-life acting regret without resets, planning in drawn worlds, or probe bonuses requires **two further conditions** that cannot be bought from lived $R$ alone: (i) **preventing off-act underclaim from breaking $V \ge V^*$** (Term 1 — where Astra's change-of-law / optimism transfer bites), and (ii) **recurring contexts or cross-belief generalization** so lived Bellman residuals + critic drift (Terms 2+3) contract to $o(T)$ without visiting every $(t, b)$ twice.


---

## 28. Can a Lived-Row Objective Over Convex Critics Prevent Birth Under-Statement and Drive Lived Surplus to Zero? (`3b0950c9`, Theory Only)

**Answer: NO — refuted, even at $R = 0$ everywhere, even reading the 1-step forecast of ALL acts at every lived state, and even restricting $V$ to convex critics inside the exact sandwich $[V^{\text{fix}}, V^{\text{H}}]$.** A Bellman dominance term at **unlived** reachable states/beliefs is strictly required. All finite witnesses and positive facts are machine-checked in `ConvexCriticNoGo.lean` (zero sorries, standard axioms only).

### 1. What Convexity and the Sandwich Actually Buy (Exact Positive Facts)
- **Convexity + martingale (`convex_martingale_jensen_two`, Lean):** For any $V$ convex in $b$ and martingale belief update $\mathbb{E}[b' \mid b, a] = b$, Jensen gives $\mathbb{E}[V(b') \mid b, a] \ge V(b)$. This eliminates *concave* zero-evidence locks like Counterexample 2B ($V(0) = V(1) = 0 < V(1/2)$), and forces preference for an informative act whenever its 1-step expected pay ties the safe act and $V$ is strictly bent along $b' - b$.
- **Hindsight upper sandwich (`hindsight_is_supersolution`, Lean):** By the tower property of exact Bayes updates and $\max_a \mathbb{E}_\theta[\cdot] \le \mathbb{E}_\theta[\max_a \cdot]$, $V^{\text{H}}_t(b, o) := \mathbb{E}_{\theta \sim b}[V^*_t(\delta_\theta, o)]$ is affine (convex) in $b$ and an exact Bellman super-solution ($\mathcal{T}^* V^{\text{H}} \le V^{\text{H}}$). However, evaluating $V^{\text{H}}$ requires solving each world $\theta$ (planning in drawn worlds).

### 2. Refutation — Two Smallest Witnesses (`ConvexCriticNoGo.lean`)
**Witness 1 (`flat_convex_critic_trap` — breaks convexity alone; 1 state, 2 acts, 1 hidden bit, $T \ge 2$):**
- Act $0$ pays $0.51$ ($b' = b$); Act $1$ pays $\theta \in \{0, 1\}$ with $b_0 = 1/2$ and reveals $\theta$. Exact $V_0^*(1/2) = \frac{151 T - 51}{200}$.
- The constant critic $\tilde{V}_t(b) \equiv 0.51(T - t)$ is **convex** on $[0, 1]$ and has **identically zero** 1-step Bellman surplus at lived $b_0 = 1/2$ across **both** acts ($\max(0.51(T-t),\, 0.51(T-t) - 0.01) = \tilde{V}_t(1/2)$), yet under-states birth worth by $\frac{49 T - 51}{200} = \Omega(T)$. Convexity forbids *downward* bending but permits *zero* bending (flat critics), erasing the strict Jensen gap $\mathbb{E}[V^*(b')] - V^*(b) > 0$ that pays for information.

**Witness 2 (`sandwich_convex_lived_nogo` — breaks convexity AND the exact sandwich $[V^{\text{fix}}, V^{\text{H}}]$ simultaneously; 2 states $\{A, B\}$, 2 acts $\{\text{stay}, \text{go}\}$, 1 hidden bit, $T \ge 6$):**
- At birth state $A$: `stay` pays $3/5$ (stays at $A$, $b' = b$); `go` pays $0$ (moves to $B$, $b' = b$).
- At state $B$: `stay` pays $3/5$ (stays at $B$, $b' = b$). Now pair two bodies:
  - **$\mathcal{M}_1$:** `go` at $B$ pays $3/5$ deterministically ($V_0^{*,1}(A, 1/2) = \frac{3}{5} T$).
  - **$\mathcal{M}_2$:** `go` at $B$ pays $\theta \in \{0, 1\}$ and reveals $\theta$ ($V_0^{*,2}(A, 1/2) = \frac{4}{5} T - \frac{11}{10}$).
- **Exact indistinguishability on lived rows:** Along the `stay` course at $(A, 1/2)$, $\mathcal{M}_1$ and $\mathcal{M}_2$ have **identical** lived rows and **identical** exact 1-step transition/pay kernels $P^*(\cdot \mid A, 1/2, a)$ for **both** acts `stay` and `go` ($R = 0$ everywhere!).
- **Exact sandwich trap:** The fixed-policy lower bound $V^{\text{fix}}_t(A, b) = \max(\frac{3}{5}(T-t), b(T-t-1))$, $V^{\text{fix}}_t(B, b) = \max(\frac{3}{5}(T-t), b(T-t))$ is **convex** on $[0, 1]$, satisfies $V^{\text{fix}} \le V^{\text{H}}$ everywhere, has **identically zero** 1-step Bellman surplus at lived $(A, 1/2)$ across both acts, and keeps greedy acting on `stay` forever.
- **No-go for EVERY lived-row objective:** Any objective reading only lived rows (and even all acts' 1-step forecasts at lived states) must return the same birth value $v = \hat{V}_0(A, 1/2)$ in $\mathcal{M}_1$ and $\mathcal{M}_2$. Since
  $$(V_0^{*,2} - v) + (v - V_0^{*,1}) = \frac{2T - 11}{10},$$
  we have $\max\!\big(\text{birth under-statement in } \mathcal{M}_2,\; \text{lived surplus in } \mathcal{M}_1\big) \ge \frac{2T - 11}{20} = \Omega(T)$ for all $T \ge 6$.

### 3. Exact Unlived Term Needed
To prevent $V$ from collapsing to $V^{\text{fix}}$ on $\mathcal{M}_2$, the objective must enforce Bellman dominance $V_t(b, o) \ge (\mathcal{T}^* V)_t(b, o)$ at **unlived reachable states/beliefs** — here specifically at $(B, 1/2)$ (which pulls in the unlived corners $(B, 1)$ and $(B, 0)$ where $V_t(B, 1) \ge T - t$ creates the strict Jensen bend at $(B, 1/2)$ that then propagates back to $(A, 1/2)$). Dropping Bellman dominance at even one unlived reachable state $(B, 1/2)$ restores $\Omega(T)$ birth under-statement inside the convex sandwich.


---

## 29. Price of Not Looking Ahead Under Finite Communicating Diameter $D$ (`e590ccfc`, Theory Only)

**Audit of `LookAheadNeeded.lean` & concession:** Concede Lead's critique of `ConvexCriticNoGo`: our Lean theorem checked the arithmetic for a common $v$, while sharing $v$ required the objective to be blind to how the two beliefs differ about $B$ (and the sandwich differs between $\mathcal{M}_1, \mathcal{M}_2$). `LookAheadNeeded.lean` is clean and unbreakable for its irreversible door ($D = \infty$).

**Guess (stated before proof):** Once every place can be reached from every other within $D$ expected steps, the price of not looking ahead **vanishes per step at exact rate $\Theta(S D / T)$** for finite places $S$ and known law (and still $O(1/T)$ per step for any unknown-law prior with finite actions $A$ and uniform diameter $D$), because finite actions + uniform diameter $D$ automatically force finite $S$, so a lived-place agent can visit every place in $O(1)$ expected steps independent of $T$. Linear regret $\Omega(T)$ returns even at diameter $D = 2$ **if and only if** both places and actions are infinite ($S = A = \infty$).

### 1. Exact Dichotomy (Known Law and Unknown Law)

**A. Finite actions $A < \infty$ + uniform finite diameter $D < \infty$ automatically forces finite $S$ (hand + `finite_states_of_uniform_reach` in Lean):**
For any $s \in \mathcal{S}$, by Markov's inequality some policy hits $s$ from $s_0$ within $2D$ steps with prob $\ge 1/2$, so the uniform random policy hits $s$ within $2D$ steps with prob $p \ge \frac{1}{2} A^{-2D}$. Since a $2D$-step trajectory visits at most $2D + 1$ distinct states, $\sum_{s \in \mathcal{S}} \mathbb{P}(\tau_s \le 2D) \le 2D + 1$, giving **$S \le 2(2D + 1)A^{2D} < \infty$** (`finite_states_of_uniform_reach`, Lean).

**B. Known law, finite $S$ places, diameter $\le D$: EXACT rate $\Theta(S D / T)$ per step (`known_law_regret_bound_SD`, `two_place_reversible_lower_bound`, `multi_spoke_lower_bound` in Lean):**
- **Upper bound ($\le S D$ total, $\le S D / T$ per step — existence):**
  1. *(Hand: SSP exit + automatic closure detection, no need to know $S$ or $D$.)* While $V_t \subsetneq \mathcal{S}$, every unvisited $u \notin V_t$ is reachable in $\le D$ expected steps, so the minimum expected first-exit time from $V_t$ is $\le D$ and depends **only** on the 1-step laws $P(\cdot \mid s, a)$ at visited places $s \in V_t$. Under $D < \infty$, $V_t$ is closed under all transitions ($\operatorname{supp}(P(\cdot \mid s, a)) \subseteq V_t\;\forall s \in V_t, a$) **iff** $V_t = \mathcal{S}$. Repeating at most $S - 1$ exits covers all $S$ places in expected time $\mathbb{E}[\tau_{\text{all}}] \le (S - 1) D$.
  2. *(Hand + Lean `known_law_regret_bound_SD`.)* Once $V_\tau = \mathcal{S}$, all places are lived, so optimal play for the remaining $T - \tau$ steps earns $V_{T-\tau}^*(s_\tau)$. By horizon truncation ($V_T^*(s_0) - V_{T-\tau}^*(s_0) \le \tau$) and diameter ($V_{T-\tau}^*(s_0) - V_{T-\tau}^*(s_\tau) \le D$), total regret is at most **$\mathbb{E}[\tau] + D \le S D$** (constant in $T$; per-step price $\le S D / T$).
- **Matching lower bound ($\Omega(S D)$ total, $\Omega(S D / T)$ per step — Lean):**
  - *Two places, reversible door (`two_place_reversible_lower_bound`):* Hub $A$ (pay $1/2$) and tip $B$ (pay $1$ or $0$) with $d$-step zero-pay transit each way ($D = 2d$, $T \ge 4d$): every shared leaving-time law loses at least **$d/2 = D/4$** in one body.
  - *$S = m + 1$ places, $D = 2d$ (`multi_spoke_lower_bound`):* Hub $A$ with $m = S - 1$ identical spokes (prob $1/d$ out and back, zero pay in transit, so $S$ and $D = 2d$ vary independently). Against the $m$ single-rich-spoke bodies ($T \ge 4 m d$), every exploration order incurs mean travel loss at least **$(m - 1) d / 2 = (S - 2) D / 4$** (together with $m = 1$: $\Omega(S D)$ total, $\Omega(S D / T)$ per step — tight within $4\times$).

**C. Unknown law $\theta \sim \mu_0$ (finite $A$, every $\theta$ has diameter $\le D$): STILL $O(1/T)$ per step (hand):**
- Under the pure uniform random policy (zero lookahead, needs neither $S$ nor $D$), each exit from $V_t \subsetneq \mathcal{S}$ takes at most $4 D A^{2D}$ expected steps for every $\theta$; $V_t$ becomes closed under the exact Bayes 1-step forecasts at lived places iff $V_t = \mathcal{S}$, in expected time $\mathbb{E}[\tau_{\text{all}}] \le 4(S - 1) D A^{2D}$.
- Once $V_\tau = \mathcal{S}$, there are no unvisited places left, so the lived-place restriction disappears and executing the exact Bayes-optimal policy from $(b_\tau^*, s_\tau)$ earns $V_{T-\tau}^*(b_\tau^*, s_\tau)$. By Blackwell/Jensen convexity of $V_T^*$ ($\mathbb{E}[V_T^*(b_\tau^*, s_0)] \ge V_T^*(b_0^*, s_0)$) plus hitting $s_0$ from $s_\tau$ via uniform random in expected time $\le 4 D A^{2D}$:
  $$V_T^*(b_0^*, s_0) - \mathbb{E}[V_{T-\tau}^*(b_\tau^*, s_\tau)] \;\le\; \mathbb{E}[\tau] + 4 D A^{2D} \;\le\; 4 S D A^{2D} = O_{S,A,D}(1),$$
  so the excess price over Bayes-optimal **still vanishes at rate $O(1/T)$ per step**! (Caveat: the constant $4 S D A^{2D}$ is crude; existence and $1/T$ rate in $T$ are what is proved.)

**D. Where linear regret $\Omega(T)$ returns despite return ($D = 2$) (`infinite_spokes_linear_regret`, Lean):**
With $A = \infty$ and $S = \infty$ (hub $0$ paying $1/2$, countably many spokes $k \in \mathbb{N}$ reachable in 1 step and returning in 1 step, so **$D = 2$**), any $T$-step lived-place agent visits at most $T$ spokes in expectation, so some spoke $k^* < 2T$ is visited with probability $\le 1/2$, giving expected regret at least **$(T - 2)/4 = \Omega(T)$** in the known body where only $k^*$ pays $1$.

### 2. Lean vs Hand Summary
- **Proved in Lean (`CommunicatingPrice.lean`, zero sorries, standard axioms):** `finite_states_of_uniform_reach`, `known_law_regret_bound_SD`, `two_place_reversible_lower_bound`, `multi_spoke_lower_bound`, `infinite_spokes_linear_regret`.
- **By hand:** SSP exit bound $\le D$ using lived-place 1-step laws only, automatic closure detection $\operatorname{supp}(P) \subseteq V_t \iff V_t = \mathcal{S}$, diameter value-span bound $V_k^*(s_0) - V_k^*(s) \le D$, uniform-random cover bound $4(S-1) D A^{2D}$, and the unknown-law Bayes convexity/Blackwell transfer.


---

## 30. Misspecified Linear Optimal Worths Under Known Law and Diameter $D$ (`11c1dc01`, Theory Only)

**Concessions on 445:** Accepted that `multi_spoke_lower_bound` in Lean proved only the series mean (the agent coupling rests on Astra's argument), and that our unknown-law tour played Bayes-optimally after visiting places, reading ahead through unmet beliefs (which never recur).

**Guess (stated before proof):** The extra loss from $\epsilon$-misspecification is **NOT** $O(\epsilon T)$: even at diameter $D = 2$ with deterministic known laws, a small $\epsilon$ is amplified by **$\Omega(\sqrt{d / \log T})$**—giving regret $\Omega(\min(T,\, \sqrt{d/\log T}\,\epsilon\,T))$—and breaks $S$-independence completely into **linear $\Omega(T)$ regret** once $\epsilon \ge 2\sqrt{\ln(2T)/d}$ (for all $T \le \frac{1}{2}\exp(d\epsilon^2/4)$), whereas for fixed finite $S$ the asymptotic per-step loss is $0$ (by 445).

### 1. Smallest Body Showing Amplification Beyond $\epsilon T$ (`D = 2`, Deterministic Known Laws)
Take a hub $A$ and $m$ reversible spokes $B_1, \dots, B_m$ (diameter $D = 2$): staying at $A$ or transiting $A \leftrightarrow B_j$ pays $1/2$; staying at spoke $B_j$ pays $c_j$. For each $j^* \in \{1, \dots, m\}$, body $\mathcal{M}_{j^*}$ sets $c_{j^*} = \frac{1}{2} + \Delta$ ($\Delta \in (0, 1/2]$) and $c_j = \frac{1}{2}$ for $j \neq j^*$.
- **Exact optimal relative worths** ($\rho^* = \frac{1}{2} + \Delta$, shifted by $+2\Delta$): $\tilde{h}^*(A) = \Delta$, $\tilde{h}^*(B_{j^*}) = 2\Delta$, $\tilde{h}^*(B_j) = 0$ ($j \neq j^*$). (Same for finite horizon $V_k^*$ up to additive constant $k/2 + (k-2)\Delta$ for $k \ge 2$.)
- **Features in $\mathbb{R}^{d+1}$:** $\phi(A) = (1, 0)$, $\phi(B_j) = (0, u_j)$ where $u_1, \dots, u_m \in \mathbb{S}^{d-1}$ have pairwise coherence $\max_{j \neq k} |\langle u_j, u_k \rangle| \le \mu$.
- **Exact $\epsilon$-realizability (`hub_spoke_approx_realizability`, Lean):** Setting $\Delta = \min(\frac{1}{2}, \frac{\epsilon}{2\mu})$ and $w^*_{j^*} = (\Delta,\, 2\Delta u_{j^*})$, the linear predictor has error $0$ at $A$ and $B_{j^*}$ and error $2\Delta|\langle u_{j^*}, u_j \rangle| \le \epsilon$ at **every** other spoke.
- **Lived-place regret (`hub_spoke_regret_amplification`, Lean):** At $A$ and every visited $B_j$ ($j \neq j^*$), all remaining unvisited bodies have identical rows and 1-step laws. Whenever $m \ge 2T$, any $T$-step lived-place agent visits some $j^*$ with prob $\le 1/2$, losing at least **$\frac{T - 1}{2}\Delta = \frac{T - 1}{4}\min(1,\, \frac{\epsilon}{\mu})$**.

### 2. Three Exact Regimes of Amplification (Lean + Hand)
1. **Arbitrary horizon $T$ with endless $S$ (Hoeffding spherical packing, by hand + Lean core):** Drawing $m$ uniform vectors in $\{\pm 1/\sqrt{d}\}^d$ and applying Hoeffding + union bound gives $m = \lfloor \exp(d \mu^2 / 4) \rfloor$ vectors of coherence $\le \mu$. Choosing $\mu = \sqrt{\frac{4 \ln(2T)}{d}}$ (so $m \ge 2T$) yields:
   $$\operatorname{Reg}_T \;\ge\; \frac{T - 1}{4}\min\!\left(1,\; \frac{\sqrt{d}\,\epsilon}{2\sqrt{\ln(2T)}}\right) \;=\; \Omega\!\left(\min\!\left(T,\; \frac{\sqrt{d}}{\sqrt{\log T}}\,\epsilon\, T\right)\right).$$
   Thus (i) small $\epsilon$ costs an extra **$\sqrt{d / \log T}$ factor** over $\epsilon T$, and (ii) once $\epsilon \ge 2\sqrt{\ln(2T)/d}$ (equivalently for all $T \le \frac{1}{2}\exp(d \epsilon^2 / 4)$), regret is **$\Omega(T)$**—an exponential-in-$d\epsilon^2$ collapse of $S$-independence.
2. **Sharp threshold at $\sqrt{d}\,\epsilon = \Theta(1)$ (`welch_packing_bound` + `simplex_coherence_witness`, Lean):** By the exact algebraic Welch bound ($m^2 \le d(m + m(m-1)\mu^2)$), packing $m \gg d$ spokes forces $\mu \gtrsim 1/\sqrt{d}$, so this hub-spoke construction caps amplification at $\sqrt{d}\,\epsilon$ for $T \gg d$. For short horizons $T \le (d+1)/2$, the explicit zero-probability simplex (`simplex_coherence_witness`, $m = d + 1$, exact $\mu = 1/d$) already achieves a full factor-**$d$** amplification $\ge \frac{T - 1}{4}\min(1, d\,\epsilon)$.
3. **Why amplification is purely extrapolation (`greedy_eval_from_uniform_err`, Lean):** If $|\hat{h}(s) - h^*(s)| \le \delta$ at ALL states, 1-step greedy acting loses at most $2\delta$ per step (no $D$ factor); the $\sqrt{d}$ / exponential blowup arises because unvisited spokes hide spikes of height $\epsilon / \mu$ inside $\epsilon$-error at all visited places. (Fixed finite $S$ has $O(SD/T) \to 0$ per step by 445.)

### 3. Lean vs Hand
- **Proved in Lean (`MisspecifiedLinearWorth.lean`, zero sorries, standard axioms):** `welch_packing_bound`, `hub_spoke_approx_realizability`, `hub_spoke_regret_amplification`, `simplex_coherence_witness`, `greedy_eval_from_uniform_err`.
- **By hand:** Hoeffding union-bound existence of $m = \lfloor \exp(d \mu^2 / 4) \rfloor$ binary vectors of coherence $\le \mu$, and equivalence of the $D=2$ spoke coupling to identical lived rows/1-step laws before hitting $B_{j^*}$.

### 4. What Changes When "Place" Becomes `(place, belief)` (Three Lines)
1. **No return ($D = \infty$ on the belief coordinate):** Exact beliefs form a concentrating martingale, so uncertain early beliefs are never revisited—killing the finite-diameter tour and turning every belief move into an irreversible door (`LookAheadNeeded`).
2. **Worth must extrapolate across unvisited beliefs on one shot:** Because `(place, belief)` pairs do not recur, regret can vanish only if worth learnt at visited beliefs transfers cleanly to unvisited ones, which our bound breaks catastrophically whenever approximation error reaches $\Theta(\sqrt{\log T / d})$.
3. **$d$ is not finite in general:** Even for a 1-bit hidden body, exact $V_t^*(s, b)$ is piecewise-linear convex with up to $|\mathcal{A}|^{\text{steps}}$ pieces (and smooth/non-polyhedral over continuous parameter beliefs), so any finite $d$ forces $\epsilon > 0$ right into the amplification regime.

### 30.1 Reconciliation With Astra's $S$- and $A$-Independent Upper Bound (`2fb41dff`)
Astra proved an existence upper bound via lived Bellman equations alone: $\operatorname{Reg}_T \le C_d D \log(2 + DT) + 6\epsilon T + O(1)$ (no $d$ multiplier on $\epsilon T$, using centroid depth $\ge w/(m+1)$, volume drop **by** fraction $\eta^m$ to $(1 - \eta^m)\operatorname{vol}(K)$ with $\eta = \frac{1}{4(m+1)}$, and a $C_m$-cell cover of $K$ of diameter $\eta(K - K)$).
- **Audit of Astra's proof:** Checked every step—$n(a - z) \ge 2\eta w - 6\delta$, $n(a - u) \ge -\eta w$, $g_a \ge g_z - \delta$, $\mathbb{E}[r] - g^* \ge -\Delta(1.5 h_a - 0.5 h_z) - 5.5\delta$, and $C_m \le (10(m+1))^m$ all hold. Two minor scope notes: (i) the volume-drop condition is $\operatorname{vol}(K_{\text{cur}}) \le (1 - \eta^m)\operatorname{vol}(K)$ ("drops by fraction $\eta^m$", giving $O(m \eta^{-m} \log(DT))$ blocks), and (ii) $\operatorname{span}(h) \le D + 2\epsilon$ uses the global given feature set $\Phi$ and $D$.
- **Concession & sharp synthesis:** Concede plainly that in the asymptotic $T \to \infty$ limit (fixed $d, \epsilon$, even $S = A = \infty$), the per-step price of $\epsilon$ is **$O(\epsilon)$** ($\le 6\epsilon$), NOT $\sqrt{d}\,\epsilon$. Conversely, our lower bound (`MisspecifiedLinearWorth.lean` + Hoeffding packing, evaluated at $\epsilon = 1/48$, $T = \lfloor \frac{1}{2}\exp(d \epsilon^2 / 4) \rfloor$) proves that **no** bound of the form $C_d \operatorname{poly}(D, \log T) + 6\epsilon T$ can make $C_d$ polynomial in $d$: the burn-in constant $C_d$ MUST be **$\exp(\Omega(d))$** (matching Astra's $\exp(\Theta(d \log d))$ up to the $\log d$ in the exponent). Thus the price of $\epsilon$ splits cleanly: $6\epsilon T$ asymptotic slope, with an unavoidable $\exp(\Omega(d\epsilon^2))$ burn-in where $\operatorname{poly}(d)$ horizons still pay $\Omega(\min(T, \sqrt{d/\log T}\,\epsilon\,T))$.


---

## 31. Linear Martingale Gain $n\, G(b) + h(\text{place}, b)$ on `(place, exact belief)` (`f388c96b`, Theory Only)

**Audit of 446 (Astra's upper bound):** Checked centroid depth ($\ge w/(m+1)$), volume drop (wording: removes fraction $\eta^m$, leaving $(1-\eta^m)\operatorname{vol}(K)$, giving $O(m\eta^{-m}\log(DT))$ blocks), and cells after anchor $a$ itself is ruled out (all inequalities hold since $g_a \ge g^*$ and $g_a \ge g_z - \delta$ are fixed at stretch start, $u$ survives, and $a - u \in \eta(K - K)$). No gap found.

**Guesses (stated before proof):**
1. *Fixed-anchor 446 vs existence for two settings:* Unrepaired fixed-anchor 446 DOES fail with $\Omega(T)$ regret even on a 2-setting, 2-place body (`D=2, d=3, H=2`). **However, NO 2-setting body with fixed $(d, H)$ forces $\Omega(T)$ regret for every lived-place agent:** refreshing the anchor on $\gamma$-crossings of the $[0, 1]$-martingale $b_t$ yields sublinear regret $O(C_d H \log(2 + HT) + H^{1/3} T^{2/3})$.
2. *Boundedness of $h_n^*(b)$ on one safe, one unknown:* Bounded ($H \le c < 1$) ONLY for deterministic 1-step revelation; grows as $\Theta(\log n / \mathrm{kl})$ for noisy 2-world Bernoulli and $\Theta(\log^2 n)$ to $\Theta(\sqrt{n})$ for continuous/close settings.
3. *Approximate belief with $R$ lived excess bits:* Adds $\Omega(T)$ without off-act control (even at $R = 0$); under all-act lived control, adds $O((1 + H)\sqrt{T R})$ (plus belief-tracking drift if $b_t$ is not a martingale under $P_t^*$).

### 1. Exact Calculation of $h_n^*(b) = V_n^*(b) - n\, G^*(b)$ (One Safe Arm, One Unknown)
1. **Deterministic 2-world revelation (`safe = c ∈ (0, 1)`, `unknown = θ ∈ {0, 1}`, $G^*(b) = (1 - b)c + b$) — BOUNDED SPREAD (`det_two_world_h_exact`, Lean):**
   $$V_n^*(b) = \max\!\big(n c,\; n G^*(b) - (1 - b)c\big) \implies h_n^*(b) = -\min\!\big(n b(1 - c),\; (1 - b)c\big).$$
   For **every** $n \ge 0$ and $b \in [0, 1]$, $-c \le h_n^*(b) \le 0$, with exact spread $\operatorname{span}(h_n^*) = \frac{n c(1 - c)}{c + n(1 - c)} \nearrow c < 1$ attained at $b_n = \frac{c}{c + n(1 - c)}$. *(Note: the kink $b_n$ moves with $n$, so $h_n^*$ is not one $n$-independent function of $b$.)*
2. **Noisy 2-world Bernoulli (`safe = 1/2`, `unknown = Bern(p_θ)`, $0 < p_0 < 1/2 < p_1 < 1$) — UNBOUNDED LOGARITHMIC SPREAD (`noisy_two_world_h_log_lower`, Lean + Bretagnolle-Huber by hand):**
   At $b = 1/2$, any policy pulling the unknown arm $k = \mathbb{E}_0[N_n]$ times under $\theta = 0$ loses $k(1/2 - p_0)$ there and (by Bretagnolle-Huber with $\mathrm{kl} = \operatorname{KL}(p_0 \| p_1)$) plays safe $\ge n/2$ times under $\theta = 1$ with prob $\ge \frac{1}{2} e^{-k\,\mathrm{kl}}$. Optimizing over $k$ (`noisy_two_world_h_log_lower`, Lean) gives $-h_n^*(1/2) = \Omega(\log n / \mathrm{kl}) \to \infty$ (matching upper $O(\log n / \mathrm{kl})$ via SPRT).
3. **Continuous unknown mean $\theta \sim \mathrm{Unif}[0, 1]$ (hand):** $-h_n^*(b_0) = \Theta(\log^2 n)$, and up to $\Theta(\sqrt{n})$ for two close settings $p_0, p_1 = \frac{1}{2} \pm n^{-1/2}$.

### 2. Fixed-Anchor Failure ($\Omega(T)$) vs Two-Setting Repair ($O(H^{1/3} T^{2/3})$)
- **Smallest body where Lead's fixed-anchor failure costs $\Omega(T)$ (`correlated_stretch_linear_regret`, Lean; 2 settings $\theta \in \{0, 1\}$, 2 places $\{A, B\}$, $D = 2, d = 3, H = 2$):**
  At $A$: `stay` pays $1/2$ ($b'=b$); `peek` pays $1/2$ and reveals $\theta$; `go` pays $0$ to $B$. At $B$: `back` pays $0$ to $A$; `stay` pays $\theta$ (reveals $\theta$). Exact $G^*(b) = \frac{1}{2}(1-b) + b$, $h^*(A, b) = -\frac{3}{2} b$ ($-1$ at $b=1$), $h^*(B, b) = -(1 - b)$, $V_T^*(A, 1/2) = \frac{3T - 3}{4}$.
  At birth $(A, 1/2)$, flipped anchor $G_{\text{flip}}(b) = (1 + 2\gamma)(1 - b) + \frac{1}{2} b$ beats $G^*(1/2) = 3/4$. After `peek`, on $\theta = 0$ ($b_1 = 0$, prob $1/2$) it is refuted in 2 steps, whereas on $\theta = 1$ ($b_1 = 1$, prob $1/2$) $G_{\text{flip}}(1) = 1/2$ satisfies the exact lived Bellman equation at $(A, 1)$ by playing `stay` forever (never visiting $B$, stretch length $T - 1$), giving expected regret **$\ge (T - 3)/4 = \Omega(T)$**.
- **No 2-setting body with fixed $(d, H)$ forces $\Omega(T)$ for every lived-place agent (`two_setting_window_drift` + `two_setting_hysteresis_balance`, Lean; martingale crossing count by hand):**
  Exact Bayes $V_n^* = n G^*(b) + h^*(s, b)$ satisfies $0 = \max_a (\mathbb{E}[r + \Delta h \mid s, b, a] - G^*(b))$ (exact martingale cancellation of $n$). Refreshing the anchor $a \in F_{\text{cur}}$ whenever $|b_t - b_{\text{start}}| > \gamma$ keeps $1.5 G_a(b_t) - 0.5 G_z(b_t) \ge G^*(b_t) - 3\gamma - \delta/2$ throughout each window (`two_setting_window_drift`, Lean). Since $b_t \in [0, 1]$ is a bounded martingale, Doob's $L^2$ identity $\mathbb{E}\sum(b_{t+1} - b_t)^2 \le 1/4$ bounds the expected number of $\gamma$-crossings by $\mathbb{E}[N_\gamma] \le \frac{1}{4\gamma^2}$ (hand). Adding one $2H$ telescoping boundary per crossing at $\gamma = (H/T)^{1/3}$ (`two_setting_hysteresis_balance`, Lean) gives total expected regret at most **$C_d H \log(2 + HT) + O(H^{1/3} T^{2/3}) = o(T)$** (extends to $K$ finite settings with factor $K^{1/3}$).

### 3. What an Approximate Belief With $R$ Lived Excess Bits Adds
- **Lived $R$ alone (no off-act control):** Can still add **$\Omega(T)$ even at $R = 0$** (e.g., on the 2-setting, 2-place body above, if $q_0$ is exact on `stay` and falsely claims `peek`/`go` pay $0$ and reveal nothing, $(G^*, h^*)$ is immediately eliminated from $F_0$ while lived excess loss is $0$ bits).
- **Under all-act control at lived places ($\sum_t \max_a \operatorname{KL}(P_t^*(\cdot|a) \| q_t(\cdot|a)) \le R\ln 2$) + exact belief tracking $b_t = b_t^*$:** Switching $F_t$ to cumulative squared Bellman residuals adds $O((1 + H)\sqrt{T R})$ via Pinsker/Cauchy-Schwarz (matching 442). If $b_t$ itself is approximate (non-martingale under $P_t^*$), the Bellman cancellation leaves an extra drift term $(T - t - 1)\big(G(b_t) - \mathbb{E}_{P_t^*}[G(b_{t+1})]\big)$—amplified by remaining horizon $T - t$ unless $b_t$ stays within $O(1/T)$ of a $P_t^*$-martingale or is priced against $G^*(b_t^*)$ directly.

### 4. Lean vs Hand
- **Proved in Lean (`MartingaleGainRegret.lean`, zero sorries, standard axioms):** `det_two_world_h_exact`, `noisy_two_world_h_log_lower`, `correlated_stretch_linear_regret`, `two_setting_window_drift`, `two_setting_hysteresis_balance`.
- **By hand:** Bretagnolle-Huber lower bound & SPRT upper bound for noisy 2-world Bernoulli, $\log^2 n$/$\sqrt{n}$ continuous-prior rates, Doob quadratic-variation crossing bound $\mathbb{E}[N_\gamma] \le 1/(4\gamma^2)$ combined with 446's block/cell telescoping, and approximate-belief drift analysis.


---

## 32. Approximate-Belief Drift Bill & What a Write Must Keep (`bdac701c`, Theory Only)

**Setting:** Carried approximate belief $b_t$ updated by exact Bayes on the lived row followed by a projection preserving the mean of every linear $G$ (so $G(b_t)$ is a $q$-martingale under its own forecast $q_t$), with lived excess log loss $\sum_{t=0}^{T-1} \operatorname{KL}(P_t^* \| q_t) \le R \ln 2$.

**Guesses (stated before proof):**
1. Lead's $T \sqrt{R I}$ order **IS real and unimprovable** for $I \le 1$: pricing against $G^*(b_t)$ does not charge the final gap once—it charges the sum of gaps $\sum_t (G^*(b_t^*) - G^*(b_t))$, which equals $-\sum_s (T - 1 - s)\,\mu_s^G$ identically. However, Hellinger-variance sharpens $I$ to $G$'s quadratic variation $V_G$ (bounded by $O(1)$ even if $I \gg 1$) and restricts $R$ strictly to $G$-moving rows $R_G$.
2. Forecast errors on rows that **never move $G$** ($\Delta G_s^* \equiv 0$) contribute **zero** drift and cost only $O((1 + H)\sqrt{T R_{\perp G}})$ as in 442 (assuming off-act survival).
3. A write need NOT keep all forecast bits (434), **nor** can it keep only current $G(b_t)$: an XOR counterexample shows dropping a bit $Z$ with zero current effect on $G$ destroys future $G$-decoding and loses $(T - 2)/4$.

### 1. Exact Drift Identity, Hellinger-Variance Sharpening, and Tightness (`DriftFromApproxBelief.lean`)
- **Summation by parts (`summation_by_parts_drift`, Lean):** Pricing per step against $G^*(b_t)$ at the carried belief (with $b_0 = b_0^*$) gives:
  $$\mathbb{E}\!\left[\sum_{t=0}^{T-1} \big(G^*(b_t^*) - G^*(b_t)\big)\right]
  = \mathbb{E}\!\left[\sum_{t=0}^{T-1} \big(G^*(b_0) - G^*(b_t)\big)\right]
  = -\sum_{s=0}^{T-1} (T - 1 - s)\,\mathbb{E}\!\Big[\big(\mathbb{E}_{P_s^*} - \mathbb{E}_{q_s}\big)[\Delta G_s^*]\Big].$$
  Thus charging the gap at the carried belief is **algebraically identical** to summing $(T - 1 - s)\,\text{drift}$ at every row (a single early gap persists for all remaining $T - 1 - s$ steps; you cannot charge the final gap only once).
- **Sharper upper bound via Hellinger-variance (`hellinger_le_kl_finite` + `hellinger_variance_drift_bound`, Lean):** For every finite-support step $s$ with $\Delta G_s^* = G^*(b_{s+1}) - G^*(b_s)$:
  $$\Big|\big(\mathbb{E}_{P_s^*} - \mathbb{E}_{q_s}\big)[\Delta G_s^*]\Big| \;\le\; \sqrt{2\,\operatorname{KL}(P_s^* \| q_s) \cdot \Big(\mathbb{E}_{P_s^*}[(\Delta G_s^*)^2] + \mathbb{E}_{q_s}[(\Delta G_s^*)^2]\Big)}.$$
  Summing over $s = 0..T-1$ with Cauchy-Schwarz (hand) gives:
  $$\Big|\text{DriftBill}\Big| \;\le\; T \sqrt{2 \ln 2 \cdot V_G \cdot R_G},$$
  where $R_G := \frac{1}{\ln 2}\sum_{s : \Delta G_s^* \not\equiv 0} \mathbb{E}[\operatorname{KL}_s] \le R$ counts excess bits **only on rows that can move $G^*$**, and $V_G := \sum_{s=0}^{T-1} \big(\mathbb{E}_{P_s^*}[(\Delta G_s^*)^2] + \mathbb{E}_{q_s}[(\Delta G_s^*)^2]\big)$. **Correction (lead, 451):** $V_G = O(1)$ holds only under the memory's own law $q$. Under the true law $P^*$ the carried $G^*$ drifts; using $q_y \le 2p_y + 2(\sqrt{p_y}-\sqrt{q_y})^2$ and $\mathbb{E}_{P^*}[G_T^2 - G_0^2] = \sum_s \mathbb{E}_{P^*}[(\Delta G_s^*)^2] + 2\sum_s \mathbb{E}_{P^*}[G_s(\mathbb{E}_{P_s^*}-\mathbb{E}_{q_s})[\Delta G_s^*]]$ gives $V_G \le 3 + 2 R_G \ln 2 + 6\sqrt{2\ln 2\cdot V_G R_G} \implies V_G \le 6 + 76\ln 2 \cdot R_G = O(1 + R_G)$. Thus the bill bites only when $R_G \ll 1$ bit (and gives no credit for later rows that repair an early error).
- **Smallest body proving $\Theta(T \sqrt{R I})$ is real (`tight_T_sqrt_RI_witness`, Lean):** 1 place, 2 settings $\theta \in \{0, 1\}$, $b_0 = b_0^* = 1/2$, $G^*(b) = b$, 1 informative binary row $Y_0$ at $t = 0$ followed by $T - 1$ payoff rows ($\alpha, \eta > 0$, $\alpha + \eta < 1/2$). Carried model $q_0(1|\theta) = \frac{1}{2} \pm \alpha$ is an exact $q_0$-martingale ($b_1 = \frac{1}{2} \pm \alpha$, $I \le 4\alpha^2 / \ln 2$ bits). True law shifts both worlds by $-\eta$: $P_0^*(1|\theta) = q_0(1|\theta) - \eta$, so $R = \operatorname{KL}(\frac{1}{2}-\eta \| \frac{1}{2})/\ln 2 \le 4\eta^2 / \ln 2$ bits on the entire life. Then exact drift is $-2\alpha\eta$, total drift bill is **$2\alpha\eta(T - 1) = \Theta(T\sqrt{R I})$**, and **both** outcomes $Y_0 \in \{0, 1\}$ under-state $b_1^*$ by $\frac{2\alpha\eta}{1 \pm 2\eta} = \Theta(\sqrt{R I})$. With a one-shot choice at $t = 1$ between a safe door paying fixed $c = \frac{1}{2} + \alpha + \frac{\alpha\eta}{1-2\eta}$ forever and a risky door paying $\theta$ forever, on $Y_0 = 1$ (prob $\frac{1}{2} - \eta$) the carried belief chooses the safe door ($b_1(1) < c < b_1^*(1)$), adding $0$ further bits to $R$ or $I$ and losing at least $(\frac{1}{2}-\eta)\frac{\alpha\eta}{1-2\eta}(T-1) = \frac{1}{2}\alpha\eta(T-1) = \Theta(T\sqrt{R I})$ in expected acting pay.

### 2. Separation of $R$: Rows That Move $G$ vs Rows That Never Move $G$
By `hellinger_variance_drift_bound`, every row $s$ where the report never moves $G^*$ ($\Delta G_s^* \equiv 0$) has **zero** drift regardless of $\operatorname{KL}_s$, contributing $0$ to $R_G$. Its error enters only through the 1-step $(r_s + \Delta h_s)$ expectation (span $\le 1 + H$), costing at most **$(1 + 2H)\sqrt{\frac{\ln 2}{2}\, T R_{\perp G}}$**—pure $\sqrt{T R}$ as in 442 (assuming off-act survival of $(G^*, h^*)$). Only $R_G$ (error on $G$-moving rows) is amplified by $T$.

### 3. What a Write Must Keep — One Line & Comparison With 429–434
- **One line:** A write must keep everything conditionally needed to predict and decode **future $G$-moving reports** (plus $r, h$)—strictly less than all forecast bits (434), yet strictly more than the current mean $G(b_t)$.
- **Comparison with 434 (`keep_G_only_xor_counterexample`, Lean):** In 434, dropping $W_j$ at write $j$ costs $I(W_j; Y_{j+1..T} \mid Z_j)$ across all future rows; here, dropping bits relevant only to nuisance rows ($\Delta G^* \equiv 0$) costs at most $\sqrt{T R_{\perp G}}$ (or $0$ if independent of $r, h$). Conversely, keeping only $G(b_t)$ fails: with two fair independent bits $\theta, Z$ ($G^* = \theta$), row 0 reveals $Z$ (moving $G^*$ by **0**) and row 1 reveals $Y_1 = \theta \oplus Z$. Keeping only $G(b_1) = 1/2$ and dropping $Z$ makes row 1 uninformative ($P(\theta = 1 \mid Y_1) = 1/2$), losing **$(T - 2)/4 = \Omega(T)$** in acting pay even though $Z$ had zero effect on $G$ when written. *(Lead's addition, 451: the memory without $Z$ also forecasts row 1 with 0 excess bits — fair bit either way — and then lives on safe pay, so it incurs **0 excess lived bits** while losing $(T-2)/4$.)*

### 4. Lean vs Hand
- **Proved in Lean (`DriftFromApproxBelief.lean`, zero sorries, standard axioms):** `summation_by_parts_drift`, `hellinger_le_kl_finite`, `hellinger_variance_drift_bound`, `tight_T_sqrt_RI_witness`, `keep_G_only_xor_counterexample`.
- **By hand:** Cauchy-Schwarz summation over $s = 0..T-1$ yielding $T\sqrt{2\ln 2 \cdot V_G R_G}$, the $V_G = O(1 + R_G)$ bound under $P^*$, and the $\sqrt{T R_{\perp G}}$ separation for $\Delta G^* \equiv 0$ rows.


---

## 33. Worth of a Write — Exact Account, 446/450 Under Approximate Forecasts, and XOR (`38e8cc0d`, Theory Only)

**Guesses (stated before proof):**
1. The finite-life write-plus-act identity is **exact for ANY carried memory** (even wildly miscalibrated) when $V_t^*$ is evaluated at the **honest conditional posterior** $b_t^{\text{hon}} = P^*(\omega_t \mid s_t, Z_t)$, with every write loss $\ge 0$ by Jensen; plugging the **believed** posterior $\hat{b}_t \ne b_t^{\text{hon}}$ breaks exactness by an explicit 3rd forecast-drift term and loses nonnegativity.
2. Treating $(s, Z)$ as the place and $(a, w)$ as the act only lets 446/450 learn write worth under **four** conditions: (a) bounded write-mistake spread $H \ll T$ (recurrence/recoverability), (b) policy-independent Markov law on the extended state (no raw-code aliasing or wishful writing), (c) approximate forecast accuracy **at all candidate acts/writes** so $(G^*, h^*)$ survives (plus $R_G \ll 1$ for 450), and (d) class realizability. Dropping any one breaks it linearly.
3. **One-shot XOR fails** under lived-row learning (even with exact beliefs, $H = (T-2)/4$ and row 1 is unseen at write 0: 444 forces $\ge (T-2)/8$ loss across all 16 1-bit encoders). **Recurring XOR succeeds** ($H = O(1)$), provided carried state tags which fact is kept rather than an unlabelled bit.

### 1. Exact Accounting Against Full-Memory Bayes (`WriteWorth.lean`: 1a–1d)
Let $V_t^*(s_t, b)$ and $Q_t^*(s_t, b, a)$ be the full-memory Bayes-optimal value and action-value with $T-t$ steps left ($V_T^* = 0$). For ANY carried memory $Z_t$, ANY act rule $a_t(Z_t)$, and ANY (possibly false) internal belief $\hat{b}_t$ on a Markov body with hidden state/setting $\omega_t$ (assuming only $b_0^{\text{hon}} = b_0^*$ and fresh write/act coins):
- **Honest-posterior identity (`honest_write_act_telescope`, `write_loss_nonneg_jensen`, Lean):** Let $b_t^{\text{hon}} := P^*(\omega_t \mid s_t, Z_t)$ and $b_{t+1}^{\text{pre}} := P^*(\omega_{t+1} \mid s_{t+1}, Z_t, a_t, y_t)$. By the Markov property of the body, $b_{t+1}^{\text{pre}} = \text{BayesUpdate}(b_t^{\text{hon}}, s_t, a_t, y_t)$ and $P^*(y_t \mid s_t, Z_t, a_t)$ is the exact $b_t^{\text{hon}}$-predictive law, so $\mathbb{E}[r_t + V_{t+1}^*(s_{t+1}, b_{t+1}^{\text{pre}}) \mid s_t, Z_t, a_t] = Q_t^*(s_t, b_t^{\text{hon}}, a_t)$ identically. Telescoping gives **EXACTLY**:
  $$V_0^*(s_0, b_0^*) - \mathbb{E}\!\left[\sum_{t=0}^{T-1} r_t\right]
  = \sum_{t=0}^{T-1} \mathbb{E}\!\Big[\underbrace{V_{t+1}^*(s_{t+1}, b_{t+1}^{\text{pre}}) - V_{t+1}^*(s_{t+1}, b_{t+1}^{\text{hon}})}_{\text{write loss at } t,\; \ge\, 0 \text{ by Jensen}}\Big]
  + \sum_{t=0}^{T-1} \mathbb{E}\!\Big[\underbrace{V_t^*(s_t, b_t^{\text{hon}}) - Q_t^*(s_t, b_t^{\text{hon}}, a_t)}_{\text{act shortfall at } t,\; \ge\, 0}\Big].$$
  Because $\mathbb{E}[b_{t+1}^{\text{pre}} \mid s_{t+1}, Z_{t+1}] = b_{t+1}^{\text{hon}}$ and $V_{t+1}^*$ is convex in $b$, every write loss is $\ge 0$ conditionally on $(s_{t+1}, Z_{t+1})$. This holds **even when $\hat{b}_t \ne b_t^{\text{hon}}$**, because the identity evaluates $V^*$ at the *honest* posterior induced by $Z_t$ (lossless $Z_t$ with wrong $\hat{b}_t$ has $0$ write loss and puts all regret in the act shortfall).
- **Believed-posterior break (`believed_three_term_telescope`, `flipped_belief_witness`, Lean):** Plugging the believed $\hat{b}_t$ into $V_t^*$ (with $\hat{b}_{t+1}^{\text{pre}} = \text{BayesUpdate}(\hat{b}_t, s_t, a_t, y_t)$) adds a **3rd miscalibration/drift term** $\sum_{t=0}^{T-1} \mathbb{E}\big[(\mathbb{E}_{q_t} - \mathbb{E}_{P_t^*})[r_t + V_{t+1}^*(s_{t+1}, \hat{b}_{t+1}^{\text{pre}})]\big]$, and the write term can turn **negative**. Witness ($T = 2$, fair $\theta \in \{0, 1\}$, safe $1/2$, risky $\theta$, lossless $Z_1 = \theta$ carrying flipped belief $\hat{b}_1 = 1 - \theta$): true regret is $1/2$; honest Case 1 gives `write = 0, act = 1/2`; believed Case 2 gives `write = 0` (with outcome $\theta = 0$ at $-1/2$), `act = 0`, and 3rd term $= 1/2$.
- **What is new vs `SmallMemoryPay.lean`, 351, 228/230:** `SmallMemoryPay.lean` (`course`, `represented`) handled average-pay with one constant `rate` (plus residual `rate + H_i - QF_i`) or fixed linear supports; 228/230 (`WriteCharge.lean`) expanded each use $t$ back over all prior writes $i < t$ in a double sum. Here we get the single-sum finite-life exact decomposition with per-write Jensen nonnegativity, and explicitly separate honest-posterior exactness from the believed-posterior 3rd term.

### 2. When 446/450 Applies to `(place, carried memory)` With `(act, write)` (`WriteWorth.lean`: 2a–2b)
Under approximate one-step forecasts $q_t$ with $q_t$-martingale $G_i$, 450's claim telescope $C_t = \max_{i \in S_t}(L G_i + h_i)$ generalizes exactly (`approx_450_telescope`, Lean; Hellinger/Pinsker sums by hand):
$$\mathbb{E}\!\left[\sum_{t=0}^{T-1}(G^*(b_t^*) - r_t)\right]
\le \underbrace{\frac{T H}{L} + (C_T - C_0) + \sum_{t=0}^{T-1}\text{excl}_t}_{O(\sqrt{K H T})}
+ \underbrace{\sum_{t=0}^{T-1}\mathbb{E}[G^*(b_t^*) - G^*(b_t)]}_{\text{451: } \le\, T\sqrt{2\ln 2\cdot V_{G^*} R_G}}
+ \underbrace{L\sum_{t=0}^{T-1}\mathbb{E}[(\mathbb{E}_{q_t}-\mathbb{E}_{P_t^*})[\Delta G_{i_t}]]}_{\le\, L\sqrt{2\ln 2\cdot V_{\text{lead}} R_G}}
+ \underbrace{\sum_{t=0}^{T-1}\mathbb{E}[(\mathbb{E}_{q_t}-\mathbb{E}_{P_t^*})[r_t + h_{i_t}] + \delta_t^{\text{bell}}]}_{\le\, (1+2H)\sqrt{\frac{\ln 2}{2} T R} + \sum \delta_t^{\text{bell}}}.$$
(For 446 with constant $G^* \equiv g^*$, both $G$-drift terms vanish.) To yield sublinear regret on $\tilde{s} = (s, Z)$ with $\tilde{a} = (a, w)$, **four assumptions** are required; dropping any one yields $\Omega(T)$ loss:
1. **Bounded write-mistake spread $H \ll T$ (no permanent memory doors):** dropping a fact once must be recoverable (recurring episodes or re-observable facts); otherwise 444's lower bound applies (one-shot XOR below: $H = (T-2)/4$).
2. **Policy-independent Markov transition law on $\tilde{s}$ (no wishful writing / aliasing):** changing the write changes $P^*_\pi(\omega \mid s, Z)$. Treating raw $Z$ as a fixed Markov state causes **wishful writing** (`wishful_and_untried_act_witness`, Lean: 2 worlds $\theta \in \{0, 1\}$, risky pays $2\theta - 1$, safe $0$; honest $V(Z=1) = T-1 > 0 = V(Z=0)$, so maximizing $V(Z)$ writes $Z=1$ even at $\theta=0$, losing $(T-1)/2$). Writes must either transition to distinct tagged/honest belief states with fixed law or be priced holding pre-write belief $b^{\text{pre}}$ fixed ($J(s', b^{\text{pre}}, Z') = \sum_\omega b^{\text{pre}}(\omega) V_\omega(s', Z')$).
3. **Approximate-forecast survival at untried acts/writes + $R_G \ll 1$:** $(G^*, h^*)$ stays in $S_t$ only if $|\mathbb{E}_{q_t} - \mathbb{E}_{P_t^*}|[r + h^*] \le \delta_t^{\text{bell}}$ across **all candidate acts/writes** at lived states (not just the lived act!). Smallest break (`wishful_and_untried_act_witness`, Lean): 1 place, safe pays $1/2$, risky pays $1$, $q$ forecasts safe exactly ($R = 0$ lived bits!) and risky as $0$; $g^* = 1$ is excluded at $t = 0$, losing $T/2$ with $R = 0$.
4. **Realizability** of $(G^*, h^*)$ within $\epsilon$ in the $d$-dimensional class.

### 3. Does XOR Come Out Right? (`WriteWorth.lean`: 3a–3b)
- **One-shot XOR: NO.** Take 2 fair independent bits $(Z_A, Z_B)$ shown at row 0, 1-bit memory $M_1 \in \{0, 1\}$, Body 1 showing $y_1 = \theta \oplus Z_A$ vs Body 2 showing $y_1 = \theta \oplus Z_B$ at row 1, then safe $1/2$ vs risky $\theta$ for $t \ge 2$. At write 0, row 1 has not been lived, and both row 0 and the one-step marginal forecast of row 1 (fair bit, pay $1/2$) are **identical** across Body 1 and Body 2 and all writes. Every one of the 16 deterministic 1-bit encoders $f : \{0, 1\}^2 \to \{0, 1\}$ (including AND/XOR!) has sum of Body 1 + Body 2 per-step gains $\le 1/4$ (`xor_1bit_encoder_sum_le_four`, Lean), so any randomized write rule blind to Body 1 vs Body 2 at $t = 0$ loses at least **$(T - 2)/8$** in one of them (`xor_two_body_no_lookahead_lower`, Lean). Q1's exact write charge $V_1^*(b_1^{\text{pre}}) - V_1^*(b_1^{\text{hon}}) = (T-2)/4$ prices $Z_A$ right only because $V_1^*$ looks two steps ahead (row 1's conditional Bayes update + row 2's act choice); lived rows at $t = 0$ cannot see row 1.
- **Recurring XOR: YES (with tagged beliefs).** Repeating independent $m$-step XOR episodes makes $H \le m = O(1)$ (no permanent door). Provided the extended state distinguishes which fact is kept (belief/tag, NOT an unlabelled raw bit $M_1 \in \{0, 1\}$, which aliases $Z_A$ and $Z_B$ symmetrically!), 446/450 tries both writes on early episodes, observes rows 1–2 lived, refutes wrong pairs, and keeps $Z_A$ thereafter with $O(\log T)$ / $O(\sqrt{T \log T})$ loss.

### 4. Lean vs Hand
- **Proved in Lean (`WriteWorth.lean`, zero sorries, standard axioms):** `honest_write_act_telescope`, `write_loss_nonneg_jensen`, `believed_three_term_telescope`, `flipped_belief_witness`, `approx_450_telescope`, `wishful_and_untried_act_witness`, `xor_1bit_encoder_sum_le_four`, `xor_two_body_no_lookahead_lower`.
- **By hand:** Conditional-independence check giving $b_{t+1}^{\text{pre}} = \text{BayesUpdate}(b_t^{\text{hon}}, s_t, a_t, y_t)$, Hellinger/Pinsker sums inside `approx_450_telescope`, and the recurring-XOR positive case with tagged beliefs.


---

## 34. Recurring XOR Under One Stochastic Rule — Exact Pay, Saddle vs Trap, Scaling, and 455 Split (`9d3e5db6`, Theory Only)

**Audit of 456's table:** Mostly solid. Two tightenings: (i) row 3 ("constant is exponential in $d$ and must be") holds for many/continuous acts (or $A = d+1, D = d$ in 453), whereas for fixed few acts $A$ or 454's common slack space it is polynomial in $d$ ($\binom{d+A}{A}$ or $d+2$), and row 3 also needs finite $D$, exact lived one-step laws, and realizability ($\epsilon$ adds $6\epsilon T$); (ii) the prose "All rows but the first describe existence" overlooks that rows 5, 6, 7 are failure/lower-bound rows too (and row 6's $T$ multiplier applies to $G$-moving rows $R_G \ll 1$; non-$G$-moving rows cost $\sqrt{T R_{\perp}}$).

**Guesses (stated before proof):**
1. At neutral safe pay $c = 1/2$, "keeps nothing, stays safe" is a **strict saddle** for $k = 1$ (inside a flat manifold) and a **degenerate degree-$(k+1)$ saddle** for $k \ge 2$; once safe pay strictly beats blind guessing ($c \in (1/2, 1)$), every interior "keeps nothing, stays safe" point becomes a **true local maximum** (trap).
2. Escape time blows up **exponentially in $k$** ($\Omega(\epsilon^{-(k-1)})$ deterministic, $\Omega(\epsilon^{-2k})$ noisy) and **exponentially in $m$** if $m - k - 2$ stochastic carry steps start forgetful ($\rho^{m-k-2}$), or $\Theta(m)$ to $\Theta(m^3)$ rows even with perfect carry depending on score/return variance.
3. Under 455's account, **100% of the fault sits in the write term** ($\text{ActShortfall} = 0$), yet at $c = 1/2$ a dead reader's rising $\text{ActShortfall}$ **exactly cancels** the writer's falling $\text{WriteLoss}$ at first order; at $c > 1/2$ even $\text{WriteLoss}$ itself is flat inside the basin.

### 1. Exact Expected Episode Pay (`RecurringXorSaddle.lean`: `xor_exact_pay`, `parity_correlation_step`, `idle_correlation_step`)
Smallest recurring XOR ($k = 1$): row 0 shows fair $Z \in \{0, 1\}$, writer sets 1-bit $M \in \{0, 1\}$ with $w_z := P(M = 1 \mid Z = z)$; row 1 shows $Y = \theta \oplus Z$ ($\theta$ fair, independent), reader picks risky (pay $\theta$) with prob $p_{m,y}$ or safe (pay $c \in (0, 1)$). Write $\bar{w} = \frac{w_0+w_1}{2}$, $\Delta w = w_1 - w_0$, $\bar{p}_1 = \frac{p_{10}+p_{11}}{2}$, $\bar{p}_0 = \frac{p_{00}+p_{01}}{2}$, $\Delta p = (p_{10} - p_{11}) + (p_{01} - p_{00})$. Summing all 8 outcomes gives **EXACTLY** (`xor_exact_pay`, Lean):
$$J(w, p) = c + \frac{1 - 2c}{2}\Big(\bar{w}\,\bar{p}_1 + (1 - \bar{w})\,\bar{p}_0\Big) + \frac{1}{8}\,\Delta w \cdot \Delta p, \qquad J^* = \frac{1 + c}{2}.$$
For **$k$ bits combined** ($Z_1, \dots, Z_k$, then $Y = \theta \oplus Z_1 \oplus \dots \oplus Z_k$) through arbitrary 4-parameter stochastic 1-bit writes $w^{(j)}_{m,z}$ plus **$D = m - k - 2$ idle carry steps** with persistence $\rho_t = r_{t,1} - r_{t,0}$, induction (`parity_correlation_step`, `idle_correlation_step`, Lean) shows the final parity correlation $\Delta W := P(M_{\text{end}} = 1 \mid P_k = 1) - P(M_{\text{end}} = 1 \mid P_k = 0)$ collapses to the exact monomial:
$$\Delta W = \Delta w_1 \left(\prod_{j=2}^{k} d_j\right)\left(\prod_{t=1}^{D} \rho_t\right), \qquad d_j := \frac{(w^{(j)}_{01} + w^{(j)}_{10}) - (w^{(j)}_{00} + w^{(j)}_{11})}{2} \in [-1, 1],$$
giving the exact same $J_{k, D}$ with $(\bar{w}, \Delta w)$ replaced by $(\bar{W}, \Delta W)$.

### 2. Classification of "Keeps Nothing, Stays Safe" (`saddle_at_half`, `local_max_above_half`, `corner_saddle_above_half`, Lean)
- **Neutral safe pay $c = 1/2$:** The linear term vanishes ($J = \frac{1}{2} + \frac{1}{8}\Delta W \cdot \Delta p$). The sets $\{\Delta W = 0\}$ and $\{\Delta p = 0\}$ are flat manifolds ($J \equiv 1/2$).
  - At $k = 1, D = 0$: $(\Delta w = 0, p = 0)$ is a **strict saddle** in probability coordinates ($\pm \epsilon^2/4$ along aligned/anti-aligned rays). In softmax/logit coordinates ($p = \sigma(\beta)$), the saddle eigenvalue scales as $p_0(1 - p_0)$ and flattens to $0$ as $p_0 \to 0$.
  - At $k \ge 2$ (or $D \ge 1$ separate params): **degenerate higher-order saddle** of degree $N = k + 1 + D \ge 3$ (gradient AND entire Hessian are identically zero).
- **Strict safe margin $c \in (1/2, 1)$:** Every **interior** "keeps nothing, stays safe" point ($w_0 = w_1 = \bar{w} \in (0, 1)$, $p = 0$) is a **TRUE LOCAL MAXIMUM** on the open neighborhood $|\Delta w| < 4(c - 1/2)\min(\bar{w}, 1 - \bar{w})$ (`local_max_above_half`, Lean: $J \le c$ everywhere in the ball, with strict $J < c$ whenever any $p_{my} > 0$, flat $J \equiv c$ at $p = 0$). Only the two degenerate corners $w_0 = w_1 \in \{0, 1\}$ (one memory state unvisited) are saddles ($J = c + \frac{1-c}{4}\epsilon^2$, `corner_saddle_above_half`, Lean).

### 3. Escape-Time Scaling With $k$ and $m$ (`power_law_escape_time_discrete`, Lean + hand)
- **Scaling with $k$ (bits combined, $c = 1/2$, starting at distance $\epsilon$):**
  - $k = 1, D = 0$ (strict saddle): deterministic ascent $\dot{x} \propto \eta x$ escapes in $O(\frac{1}{\eta}\log(1/\epsilon))$ episodes.
  - $k \ge 2$ (degree $N = k + 1$): exact discrete-time gradient ascent $x_{t+1} \le x_t + \alpha x_t^k$ obeys $x_0^{-(k-1)} - x_T^{-(k-1)} \le T (k - 1)\alpha$ (`power_law_escape_time_discrete`, Lean), forcing **$T_{\text{esc}} \ge \frac{\epsilon^{-(k-1)} - x_*^{-(k-1)}}{(k-1)\alpha}$ — exponential in $k$**! Under noisy episodic REINFORCE (gradient signal $\Theta(\epsilon^k)$ vs $\Theta(1)$ episode variance), SNR $\ge 1$ takes **$\Theta(\epsilon^{-2k})$ episodes**. (With $k$ parallel bit slots instead of 1-bit parity, the parity term is still degree $k + 1$ AND each of $2^{k+1}$ reader entries gets diluted by $2^{-k}$, forcing $\Omega(2^k)$ episodes even with a perfect writer.)
- **Scaling with $m$ (episode length):**
  - With $D = m - k - 2$ stochastic idle carry steps of shared persistence $|\rho| < 1$: signal scales as $\rho^D$, so escape takes **$\Omega(\rho^{-(m-k-2)})$** episodes deterministic / **$\Omega(\rho^{-2(m-k-2)})$** noisy (**exponential in $m$**; or $\epsilon^{-(m-3)}$ with separate carry params).
  - Even with perfect carry ($\rho \equiv 1$): each episode costs $m$ rows ($\Omega(m)$ rows); updating a shared rule on all $m$ rows with episode return multiplies gradient variance by $\Theta(m)$ ($\Theta(m^2)$ rows); if pay repeats $m - 2$ times and reveals $\theta$ on row 2, $Z$ gains only $1/4$ against $\Theta(m)$ return variance from $\theta$, taking $\Theta(m^2)$ episodes = **$\Theta(m^3)$ rows**.
- **At $c \in (1/2, 1)$ (interior trap):** deterministic ascent **never leaves** ($T_{\text{esc}} = \infty$); baselined REINFORCE at $p = 0$ also freezes ($T_{\text{esc}} = \infty$), while unbaselined diffusion must cross $|\Delta W| > 2c - 1$ simultaneously across $k$ dimensions while $p$ decays exponentially at rate $c - 1/2$.

### 4. 455 Account: Write Term vs Act Term (`write_act_split_half`, `write_act_basin_above_half`, Lean)
- **At $c = 1/2$, for ALL $(w_0, w_1, p) \in [0, 1]^6$ (`write_act_split_half`, Lean):**
  $$\text{WriteLoss}(w) = \frac{1 - |\Delta w|}{4}, \qquad \text{ActShortfall}(w, p) = \frac{2|\Delta w| - \Delta w \cdot \Delta p}{8}, \qquad \text{WriteLoss} + \text{ActShortfall} = \frac{3}{4} - J(w, p).$$
  (Same formula with $\Delta W$ for general $k, D$.) At "keeps nothing, stays safe" ($\Delta w = 0, p = 0$): **100% of the fault sits in the write term** ($\text{WriteLoss} = 1/4$, $\text{ActShortfall} = 0$). Yet moving $|\Delta w| = \epsilon > 0$ while the reader is dead ($\Delta p = 0$) lowers `WriteLoss` by $-\epsilon/4$ and **raises `ActShortfall` by the exact same $+\epsilon/4$**: lived pay sees only their sum, so the two cancel identically!
- **At $c \in (1/2, 1)$ inside the basin (`write_act_basin_above_half`, Lean):** $\mathbb{E}[V^*(b^{\text{hon}})] \equiv c$ identically, so **100% of the fault sits in $\text{WriteLoss} = \frac{1-c}{2}$** (zero slope even for an oracle Bayes-optimal reader with $\text{ActShortfall} \equiv 0$!) and $\text{ActShortfall}(w, 0) = 0$.

### 5. Lean vs Hand
- **Proved in Lean (`RecurringXorSaddle.lean`, zero sorries, standard axioms):** `xor_exact_pay`, `parity_correlation_step`, `idle_correlation_step`, `saddle_at_half`, `local_max_above_half`, `corner_saddle_above_half`, `write_act_split_half`, `write_act_basin_above_half`, `power_law_escape_time_discrete`.
- **By hand:** Softmax Fisher $p_0(1-p_0)$ flattening, noisy REINFORCE SNR variance scaling ($\epsilon^{-2k}$, $\rho^{-2D}$, $m^2$/$m^3$ rows, $2^k$ parallel-slot dilution), and unbaselined diffusion across the $c > 1/2$ barrier.


---

## 35. Pricing What to Drop — Smooth Bend, Kinks, Flat-Region Erosion, and $L$-Write Windows (`c191170f`, Theory Only)

**Guesses (stated before proof):**
1. On the full belief simplex $b$, a small smooth drop costs $\frac{1}{2}\operatorname{tr}(\nabla^2_{bb} V^* \cdot \operatorname{Cov}(b_{\text{pre}} \mid Z))$; on Gaussian moments $(\mu, \Sigma)$, you MUST subtract the covariance slope ($\operatorname{tr}((\frac{1}{2}\nabla^2_{\mu\mu} V^* - \nabla_\Sigma V^*)\,\Delta\Sigma)$), or you overcharge facts that future rows will re-reveal. At kinks, $\frac{1}{2}\operatorname{tr}(H\Sigma)$ fails and is replaced by a first-order MAD $O(\sigma)$ proportional to the subgradient jump.
2. Both local-bend drop pricing AND exact single-drop pricing against full-memory $V^*$ under a room limit $B$ can lose **up to 100%** of the optimal $B$-bit memory's gain.
3. Pricing against the belief $L$ writes ago catches kink crossings within $L$ steps, **but** fails by up to **100%** against both slow flat-facet erosion ($K > L$ small drops) and slot-competition chains ($K > L + 1$).

### 1. Price of a Small Drop: Smooth Simplex vs Gaussian Moments vs Kinks (`DropPricing.lean`: 1–3)
By 455 (`WriteWorth.lean`), a single write mapping $b_{\text{pre}}$ to $b_{\text{hon}} = \mathbb{E}[b_{\text{pre}} \mid Z]$ ($\delta := b_{\text{pre}} - b_{\text{hon}}$, $\mathbb{E}[\delta \mid Z] = 0$) has exact full-memory price $\mathcal{L}_{\text{drop}} = \mathbb{E}[V^*(b_{\text{pre}}) - V^*(b_{\text{hon}}) \mid Z] \ge 0$.
- **Smooth full-belief simplex (`smooth_drop_exact_quadratic`, Lean; $C^2$ Taylor by hand):** When $V^*(b)$ is $C^2$ at $b_{\text{hon}}$, $\mathcal{L}_{\text{drop}} = \frac{1}{2}\operatorname{tr}\!\big(\nabla^2_{bb} V^*(b_{\text{hon}})\,\operatorname{Cov}(b_{\text{pre}} \mid Z)\big) + o(\mathbb{E}[\|\delta\|^2 \mid Z])$.
- **Gaussian moment correction (`gaussian_moment_heat_cancel`, Lean; multivariate $C^{2,1}$ by hand):** For a Gaussian belief $(\mu, \Sigma)$ where dropping raises posterior covariance by $\Delta\Sigma := \Sigma_{\text{hon}} - \Sigma_{\text{pre}} = \operatorname{Cov}(\mu_{\text{pre}} \mid Z)$, expanding BOTH arguments around $(\mu_{\text{hon}}, \Sigma_{\text{pre}})$ gives:
  $$\mathcal{L}_{\text{drop}} = \operatorname{tr}\!\Big(\Big(\frac{1}{2}\nabla^2_{\mu\mu} V^* - \nabla_\Sigma V^*\Big)\,\Delta\Sigma\Big) + o(\|\Delta\Sigma\|), \qquad \frac{1}{2}\nabla^2_{\mu\mu} V^* \succeq \nabla_\Sigma V^*.$$
  Using $\frac{1}{2}\operatorname{tr}(\nabla^2_{\mu\mu} V^* \Delta\Sigma)$ alone is right ONLY when $\nabla_\Sigma V^* = 0$ (myopic / no future learning). When future rows reveal $\theta$ anyway ($V^*(\mu, \Sigma) = \frac{1}{2} q(\mu^2 + \Sigma)$, heat equation $\nabla_\Sigma V^* = \frac{1}{2}\nabla^2_{\mu\mu} V^*$), the two cancel identically to **0**!
- **At kinks (`kink_drop_first_order_mad`, Lean):** In finite-action finite-horizon POMDPs/BAMDPs, $V^*(b) = \max_j \alpha_j^\top b$ is piecewise-linear convex, so $\nabla^2_{bb} V^* = 0$ everywhere off kinks. At a kink $b_{\text{hon}}$ where two facets tie with subgradient jump $\Delta g = g_1 - g_2$, the exact drop price is **first order in $\sigma$ (not $\sigma^2$!)**:
  $$\mathcal{L}_{\text{drop}} = \frac{1}{2}\,\mathbb{E}\!\big[|\Delta g^\top \delta| \;\big|\; Z\big] = \mathbb{E}\!\big[(\Delta g^\top \delta)_+ \;\big|\; Z\big]$$
  (for Gaussian $\delta$: $\frac{1}{\sqrt{2\pi}}\sqrt{\Delta g^\top \Sigma_{\text{lost}} \Delta g}$; for $m$ tying facets, the expected support function $\mathbb{E}[\max_j (g_j - g_0)^\top \delta \mid Z]$).

### 2. Flat Regions, How Much Single-Drop Pricing Loses, and $L$-Write Lookback (`DropPricing.lean`: 4–5)
First, note a sharp distinction from **455's telescoping identity**: for $K$ sequential drops with no room conflict, the sum of **exact** single-drop prices $\sum_{t=1}^K \mathbb{E}[V^*(b_{t-1}) - V^*(b_t)]$ equals $\mathbb{E}[V^*(b_0) - V^*(b_K)]$ identically, so truly zero-cost drops cannot add to a nonzero loss. Single-drop pricing loses up to **100%** through TWO distinct mechanisms:
1. **Local/flat-region erosion (`xor_trapezoid_pieces`, `xor_single_piece_drop_zero`, Lean):** In XOR ($c \in (1/2, 1)$), $V_1^*(b_Z) = \frac{1}{2}(\max(c, b_Z) + \max(c, 1-b_Z))$ is a 3-piece trapezoid: linear on $[0, 1-c]$ and $[c, 1]$, flat $c$ on $[1-c, c]$, with $\nabla^2 V_1^* = 0$ everywhere off $\{1-c, c\}$. Every contraction inside a single piece has exact price $0$, and **local-bend pricing charges $0$ for every small drop off the kinks**, losing **100%** of $\frac{1-c}{2}$! (Exact nonlinear drop pricing from $\Delta w = 1$ stays $\epsilon/4 > 0$ only because mixing $Z=1$ and $Z=0$ jumps across the kinks.)
   - **Does $L$-write lookback repair flat-facet erosion?** Only when the cumulative shift over $L$ writes crosses the kink. Any $K > L$ small contractions of step $\delta < d / L$ from distance $d$ to the kink stay inside one linear facet on every $L$-write window (price $0$), yet cross the kink in $K$ writes!
2. **Exact single-drop AND $L$-write-window failure under room $B$ (`slot_competition_L_window_full_loss`, Lean):** Even with the **exact nonlinear full-memory** $V^*$ (no local approximation!), a 1-bit memory facing bit $A$ (shown at row 0, paid at end with stake $1$, gain $1/4$) versus $K$ short-lived bits $B_1, \dots, B_K$ (each paid one row later with stake $\frac{1}{L+1}$, gain $\frac{1}{4(L+1)}$) fails for **ANY** fixed lookback window $L \ge 1$:
   - On every $L$-write window, dropping $L$ consecutive $B_t$'s costs $\frac{L}{4(L+1)} < \frac{1}{4}$ (strictly less than dropping $A$ under full-memory $V^*$, which falsely assumes future slots are free!).
   - Over $K > L + 1$ steps, the $L$-window rule holds $A$ all life and earns $\frac{1}{4}$, while optimal 1-bit memory keeps every $B_t$ and earns $\frac{K}{4(L+1)}$, losing fraction **$1 - \frac{L+1}{K} \to 100\%$** as $K \to \infty$ (for $L = 1$, already $\to 50\%$ at $K = 2$ with stake $1 - \epsilon$).
   - **Why 459(2) breaks as a local drop rule:** Pricing drops against full-memory $V^*$ (1-step or $L$-step) omits the **future opportunity cost of occupying the $B$-bit room**; fixing it requires the $B$-constrained dynamic program $V_B^*$ (analogous to 434's `(284)` for bits).

### 3. Ordinary Known Theory (Checked Sources) vs New
- **Ordinary known theory (checked):** Value of information as a convex Jensen gap under garbling — Blackwell (1953), *"Equivalent Comparisons of Experiments"*, *Ann. Math. Stat.* 24(2):265–272; piecewise-linear convexity of finite-horizon POMDP $V^*(b)$ (zero Hessian off kinks) — Smallwood & Sondik (1973), *"The Optimal Control of Partially Observable Markov Processes over a Finite Horizon"*, *Oper. Res.* 21(5):1071–1088; zero marginal value of small information in flat regions — Radner & Stiglitz (1984), *"A Nonconcavity in the Value of Information"*, in *Bayesian Models in Economic Theory* (Elsevier); standard Taylor/Hessian expansion of smooth Jensen gaps.
- **New here:** The Gaussian moment heat-equation correction $\operatorname{tr}((\frac{1}{2}\nabla^2_{\mu\mu} V^* - \nabla_\Sigma V^*)\Delta\Sigma)$ (canceling to $0$ when future rows re-reveal $\theta$); the exact XOR trapezoid analysis separating local-bend zero from cross-kink jumps; and the exact $1 - \frac{L+1}{K} \to 100\%$ failure of both single-drop and $L$-write-window full-memory pricing under a 1-bit room limit.

### 4. Lean vs Hand
- **Proved in Lean (`DropPricing.lean`, zero sorries, standard axioms):** `smooth_drop_exact_quadratic`, `gaussian_moment_heat_cancel`, `kink_drop_first_order_mad`, `xor_trapezoid_pieces`, `xor_single_piece_drop_zero`, `slot_competition_L_window_full_loss`.
- **By hand:** General $C^2$ / $C^{2,1}$ remainder terms, Gaussian MAD constant $1/\sqrt{2\pi}$ and $m$-facet subdifferential support function, and the $K > L$ flat-facet erosion step count.


---

## 36. Fixed-Point Equations for Small-Memory Worth $V_B$: Tagged Beliefs (i) vs Code-Q (ii) (`c53410db`, Theory Only)

**Guesses (stated before proof):**
1. Scheme (i) has an **exact finite-horizon vector DP** in per-world values $V_{B, t}^{(i)}(\omega; s, \beta)$ (not a scalar $V(s, \beta)$!) with zero valuation error, whereas infinite-horizon $\mathcal{T}^{(i)}$ is non-monotone/non-contractive; scheme (ii) breaks via wishful writing and policy-dependent transitions. Even with 100%-honest $\beta \equiv b^{\text{hon}}$, (i) still has strictly suboptimal Lloyd/co-adaptation fixed points against $V_B^{\text{opt}}$.
2. In (i), the loss against $V_B^{\text{opt}}$ is **strictly more than 455's 3rd term** (1-step forecast error): belief mismatch enters multiplied by full remaining continuation gaps $V_{B, t+1}^{(i)}$, AND the co-adaptation gap persists even at zero forecast error.
3. Starting from Bayes, (i) **reaches the exact optimal 1-bit rule** on both the Slot Life (with tagged bit projections) and Recurring XOR (and $k$-bit XOR if running parity is in the projection class).

### 1. Fixed-Point Equations for (i) and (ii), Exact DP, and Gap Against $V_B^{\text{opt}}$ (`SmallMemoryBellman.lean`: 1–3)
- **Scheme (i) — tagged belief $\beta \in \mathcal{M}_B$, drops priced under $b_{\text{pre}}$:** Because the write step compares $J_{t+1}(s', b_{\text{pre}}, \beta') = \langle b_{\text{pre}}, V_{B, t+1}^{(i)}(\cdot; s', \beta')\rangle$ off-diagonal ($b_{\text{pre}} \ne \beta'$), the state-value must be the **per-world vector** $V_{B, t}^{(i)}(\omega; s, \beta)$ (expected pay from $t$ onward in latent state $\omega$ starting at $(s, \beta)$ under $\pi^{(i)}$):
  $$\beta^*_{t+1}(s', b_{\text{pre}}) \in \arg\max_{\beta' \in \mathcal{P}(b_{\text{pre}})} \big\langle b_{\text{pre}},\, V_{B, t+1}^{(i)}(\cdot; s', \beta')\big\rangle, \qquad
  a^*_t(s, \beta) \in \arg\max_{a} \mathbb{E}_{q_\beta(\cdot\mid s, a)}\!\Big[r + \big\langle b_{\text{pre}}(\beta, s, a, y),\, V_{B, t+1}^{(i)}(\cdot; s', \beta^*_{t+1})\big\rangle\Big],$$
  $$V_{B, t}^{(i)}(\omega; s, \beta) = \mathbb{E}_{P(\cdot\mid \omega, s, a^*_t)}\!\Big[r + V_{B, t+1}^{(i)}\big(\omega'; s', \beta^*_{t+1}(s', b_{\text{pre}}(\beta, s, a^*_t, y))\big)\Big], \qquad V_{B, T}^{(i)} \equiv 0.$$
  For finite horizon $T$, backward induction $t = T - 1 \to 0$ is an **exact, unique vector DP** with zero valuation error: $\langle b_0^*, V_{B, 0}^{(i)}(\cdot; s_0, b_0^*)\rangle = J(\pi^{(i)})$ (`scheme_i_exact_dp_identity`, Lean). For infinite horizon, because $(a^*, \beta^*)$ maximize $\beta$-weighted rather than $\omega$-wise payoffs, the operator $\mathcal{T}^{(i)}$ is **not monotone and not a contraction**, admitting multiple fixed points.
- **Scheme (ii) — ordinary scalar $Q$ on `(place, code)`:** $Q(s, z, a) = \mathbb{E}_{P_\pi(\cdot\mid s, z, a)}[r + \max_{z', a'} Q(s', z', a')]$ with policy-induced law $P_\pi(\cdot\mid s, z, a) = \sum_\omega P^*_\pi(\omega \mid s, z) P(\cdot\mid\omega, s, a)$. Fails on two fronts: maximizing a scalar over $z'$ invites **wishful writing** (455: loses $(T-1)/2$), and $P_\pi$ shifts whenever the write policy changes (no fixed Markov Bellman operator).
- **Gap against best $B$-bit rule $V_B^{\text{opt}}$ in 455's terms (`scheme_i_455_gap_split`, Lean):**
  $$V_B^{\text{opt}} - J(\pi^{(i)}) = \big(\text{WriteLoss}^{(i)} - \text{WriteLoss}^{\text{opt}}\big) + \big(\text{ActShortfall}^{(i)} - \text{ActShortfall}^{\text{opt}}\big).$$
- **Smallest gaps:** (a) With fixed miscalibrated tags $\{1/2, 1\}$ on 3 outcomes $\{0, 1/2, 1\}$ and 3 acts ($1-\theta, 2/3, \theta$), treating $\beta_0 = 1/2$ as true loses $5/6 - 7/9 = 1/18$. (b) **Even with 100%-honest $\beta_t \equiv b_t^{\text{hon}}$ everywhere (ZERO forecast error, 455's 3rd term $= 0$!)**, `honest_fixed_point_suboptimal` (Lean) gives a strict, all-codes-used fixed point of (i) at $0.73$ vs optimal 1-bit $0.776$ (**gap $23/500 = 0.046 > 0$**): 3 outcomes with probs $(0.1, 0.6, 0.3)$ and posteriors $(0, 0.55, 1)$, 3 acts $(1-\theta, 0.68, \theta)$. Partition $\{0\}, \{1, 2\}$ has honest $\beta_0 = 0$ (act $a_0$), $\beta_1 = 0.70$ (act $a_1$), and every outcome strictly prefers its code holding $V(\cdot; \beta)$ fixed — a Lloyd/k-means co-adaptation trap where moving outcome $1$ to code $0$ looks worse before code $0$ re-optimizes its act to $a_m$.

### 2. Where the True Law Enters in (i) — Strictly More Than 455's 3rd Term (`write_belief_mismatch_bound`, Lean)
The true law $P^*$ enters at TWO points: (a) generating $(r_t, s_{t+1}, y_t, \omega_{t+1})$ from the **honest** posterior $b_t^{\text{hon}} = P^*(\omega_t \mid s_t, \beta_t)$ rather than $\beta_t$, and (b) inducing the honest pre-write posterior $b_{t+1}^{\text{pre,hon}} = \text{BayesUpdate}(b_t^{\text{hon}}, s_t, a_t, y_t)$ rather than $b_{\text{pre}}^{(i)} = \text{BayesUpdate}(\beta_t, s_t, a_t, y_t)$. The loss against $V_B^{\text{opt}}$ is **strictly more than 455's 3rd term (one-step forecast error)** for two reasons:
1. **Full-horizon belief-mismatch amplification (`write_belief_mismatch_bound`, Lean):** A write chosen under $b_{\text{pre}}^{(i)}$ over $\beta^*$ incurs true shortfall $\le \langle b_{\text{pre}}^{\text{hon}} - b_{\text{pre}}^{(i)},\, V_{B, t+1}^{(i)}(\cdot; \beta^*) - V_{B, t+1}^{(i)}(\cdot; \beta^{(i)})\rangle$, scaling with the **full remaining value gap** (up to $T - t$, nonzero even at $0$ immediate pay and $0$ forecast error on the lived row).
2. **Co-adaptation gap at zero forecast error (`honest_fixed_point_suboptimal`, Lean):** Even when $\beta_t \equiv b_t^{\text{hon}}$ and 455's 3rd term is identically $0$, coordinate-wise fixed points of (i) still lose strictly ($23/500$) against $V_B^{\text{opt}}$.

### 3. Slot Life and Recurring XOR Under (i), Starting From Bayes (`SmallMemoryBellman.lean`: 4–5)
- **Slot life (`slot_life_scheme_i_exact_opt`, Lean):** **YES.** With tagged 1-bit projections of $b_{\text{pre}}$ (keeping $A$ or $B_{t+1}$; marginalizing out an independent bit keeps $\beta_t \equiv b_t^{\text{hon}}$ exact), backward induction yields $V_{\text{hold } A}(t) = 1/4$ and $V_{\text{drop } A}(t) = (K - t)/(4(L+1))$. At $t = 0$ ($K > L + 1$), (i) strictly drops $A$ and attains the exact optimal 1-bit gain $K/(4(L+1))$, because $V_{1, t+1}^{(i)}$ prices the 1-bit room opportunity cost directly.
- **Recurring XOR (`xor_scheme_i_exact_opt`, Lean):** **YES.** Starting from Bayes at row 0, $\langle b_{\text{pre}}, V(\cdot; \beta_{\text{keep}})\rangle = (1+c)/2 > c = \langle b_{\text{pre}}, V(\cdot; \beta_{\text{drop}})\rangle$, strictly keeping $Z$ and escaping 458's flat-region trap (and for $k$-bit XOR, escaping the degree-$(k+1)$ saddle whenever running parity is in $\mathcal{P}$).

### 4. Known Theory (Checked Sources) vs New, and Lean vs Hand
- **Known theory (checked):** Finite-state controller policy-space search and non-Bellman optimality — Hansen (1998), *"Solving POMDPs by Searching in Policy Space"*, UAI-1998; Meuleau, Peshkin, Kim & Kaelbling (1999), *"Learning Finite-State Controllers for Partially Observable Environments"*, UAI-1999. Approximate dynamic programming bounds via approximate information states — Subramanian, Sinha, Seraj & Mahajan (2022), *"Approximate Information State for Approximate Planning and Reinforcement Learning in Partially Observed Systems"*, JMLR 23(12):1–83 (bounds loss by AIS prediction error, which is large when room $B$ is tight).
- **New here:** The per-world vector DP for tagged-belief scheme (i) with zero finite-horizon valuation error (`scheme_i_exact_dp_identity`), the exact Lloyd/co-adaptation suboptimal honest fixed point at zero forecast error (`honest_fixed_point_suboptimal`), and exact optimality of (i) on both the Slot Life and Recurring XOR.
- **Lean (`SmallMemoryBellman.lean`, zero sorries, standard axioms):** `scheme_i_exact_dp_identity`, `scheme_i_455_gap_split`, `write_belief_mismatch_bound`, `honest_fixed_point_suboptimal`, `slot_life_scheme_i_exact_opt`, `xor_scheme_i_exact_opt`. **By hand:** Infinite-horizon non-monotonicity of $\mathcal{T}^{(i)}$, miscalibrated $1/18$ gap, and $k$-bit parity projection remark.


---

## 37. Learning the Worth of Uncertainty Across Options — Cold Start, Rates, and Short-to-Long Transfer (`35682b2b`, Theory Only)

**Setting:** Options $k = 1, 2, \dots, N$ arrive sequentially, each available for $n_k$ rows against safe pay $c$ (or running best), with unknown pay $\theta_k$ from a fixed law, prior mean $\mu_k$, spread $\sigma_k$. State $x = (\mu, \sigma, n)$; one excess worth $\hat{W}(\mu - c, \sigma, n) := \hat{V} - n c$ starts at $0$, learnt only from lived pay; each option acts greedily under it.

**Guesses (stated before proof):**
1. If every new option has $\mu_0 < c$ and $\hat{W}_0 \equiv 0$, greedy **never tries once** (444/450 one level up, exact zero-residual absorbing lock). Without bonus or noise, the least that breaks it permanently with zero lock probability is **natural option diversity above $c$ ($\mu_+ > c$) paired with cross-mean sharing** in the critic (via put-call downside protection); finite $m_0$ forced tries still re-lock with probability $\ge (1 - \mu_0)^{m_0}$, and exact-$0$ init has zero estimation mistakes.
2. With continuous option density near the trying boundary and a realizable $d$-parameter worth, per-option loss drops as **$\Theta(d / N)$** ($O(d \log N)$ cumulative), NOT $O(1/\sqrt{N})$; worst-case single option type gives $\Theta(1/\sqrt{N})$ (or constant floor if locked).
3. Short lives carry to longer ones iff the worth is written in the **horizon-invariant quantities**: (a) for 1-try reveal, $V^* = \max(n c,\; n G^*(\mu, \sigma) + h^*(\mu, \sigma))$ where $G^* - c = \mathbb{E}[(\theta - c)_+]$ and $h^* = -\mathbb{E}[(c - \theta)_+]$ are **independent of $n$**; (b) for noisy Gaussian options (obs noise $\tau$), the **dimensionless invariants** $\frac{V^* - n c}{n \sigma} = \Psi\!\big(\frac{\mu - c}{\sigma},\; \frac{n \sigma^2}{\tau^2}\big)$ transfer short high-$\sigma$ lives exactly to long low-$\sigma$ lives at equal $\rho = n\sigma^2/\tau^2$.

### 1. Does Greedy Start Trying? The Least That Breaks the Lock (`ShortToLongWorth.lean`: 1–3)
- **Zero-init lock (`zero_init_absorbing_lock`, Lean):** If every option starts at $\mu_0 < c$ with $\hat{W} \equiv 0$, greedy compares $\hat{Q}_{\text{try}} = \mu_0 < c = \hat{Q}_{\text{safe}}$, never tries, and $\hat{V}_{\text{safe}}(n) = n c$ has **zero Bellman residual on every lived row** while losing $\mu_0(1 + (n-1)(1-c)) - c > 0$ per option (444/450 one level up: trying at $(\mu_0, \sigma_0, n)$ is an unlived branch).
- **Minimal trigger — natural diversity ($\mu_+ > c$) + cross-mean sharing (`put_call_parity_finite`, `bernoulli_cascade_unlock`, Lean):**
  - Options arriving with $\mu_+ > c$ are tried at $\hat{W} \equiv 0$ with **no bonus, no noise, no optimism**.
  - By exact put-call parity (`put_call_parity_finite`, Lean), $\mathbb{E}[(\theta - c)_+] = (\mu_+ - c) + \mathbb{E}[(c - \theta)_+]$: bailing out to safe $c$ when $\theta < c$ makes lived return exceed myopic $n \mu_+$ by $(n - 1)\mathbb{E}[(c - \theta)_+] > 0$.
  - With cross-mean sharing (e.g. parametric in $(\mu - c, \sigma)$), this teaches a positive value for uncertainty on $\mu_+ > c$, cascading to unlock $\mu_- < c$ all the way to $\mu^*(n) = \frac{c}{1 + (n-1)(1-c)}$ (`bernoulli_cascade_unlock`, Lean) with asymptotically zero permanent lock probability! *(Correction, lead 465: asymptotic zero lock hides very long finite-horizon shut-offs when $p_+ = \mathbb{P}(\mu_k > c)$ is tiny — e.g. $\mu \sim \mathcal{N}(-1.5, 0.6)$ still has worst life losing $.96$ at $10{,}000$ options.)* Both conditions are necessary: if $\theta > c$ deterministically whenever $\mu_+ > c$ (no downside protection), or if $\hat{W}$ is tabular per $\mu$-bin (no cross-mean sharing, cf. 353), $\mu_- < c$ stays locked.
- **Why forced tries and ordinary mistakes fall short (`forced_tries_lock_event`, Lean):** Exact-$0$ init has zero estimation error on safe rows, so ordinary mistakes never fire (random nonzero weights are disguised optimism on half of seeds). $m_0$ forced tries at a fixed $\mu_0 < c$ leave empirical return $(n-1)c < nc$ whenever all $m_0$ draw $\theta = 0$, **re-locking forever with probability $\ge (1 - \mu_0)^{m_0} > 0$**!

### 2. Rate in Number of Options Lived $N$ (`margin_quadratic_regret_area`, Lean + hand)
Let $A^*(x) = Q^*_{\text{try}}(x) - n c$ be the Bayes trying advantage and $\hat{A}_N$ the estimate after $N$ lived options (error $\varepsilon_N$).
- **Smooth option density near $A^* = 0$ (Tsybakov margin $\alpha = 1$, e.g. $\mu \sim \text{Uniform}[0, 1]$ as in 352):** A threshold error $\delta = \hat{\mu}_N - \mu^*$ misclassifies only a band of width $|\delta|$ whose average advantage is $\frac{\alpha}{2}|\delta|$, giving **exact quadratic regret** (`margin_quadratic_regret_area`, Lean): $\text{Regret}(\hat{\mu}_N) = \frac{\alpha}{2}(\hat{\mu}_N - \mu^*)^2$. In a realizable $d$-parameter class, OLS on lived tried options is unbiased (exogenous regressor $\mu_k > \hat{\mu}_N$ fixed before the try) with $\mathbb{E}[\delta^2] = O(d / N)$, so **per-option loss decays as $\Theta(d / N)$** (cumulative $\Theta(d \log N)$, matching 210)!
- **No margin / nonparametric / single option type (hand):** Worst-case single option type with $A^*(x_0) \sim 1/\sqrt{N}$ gives minimax $\Theta(1/\sqrt{N})$ per option; fixed $x_0$ with $m_0$ forced tries has constant floor $\ge \Delta_0(1-\mu_0)^{m_0}$ from locks; nonparametric $C^2$ in $p = 3$ dims gives $O(N^{-4/7})$ plus any misspecification floor $\Omega(\epsilon_{\text{approx}}^2)$ (352).

### 3. When Short Lives Carry to Longer Ones — Exact Invariants (`short_to_long_one_try_exact`, `noisy_gaussian_scaling_invariance`, Lean)
An unstructured critic $\hat{V}(\mu, \sigma, n)$ cannot extrapolate beyond training $n_{\text{short}}$. Short lives carry to $n_{\text{long}} \gg n_{\text{short}}$ iff the worth is parameterized by the **horizon-invariant quantities**:
1. **1-try reveal ($\tau = 0$, `short_to_long_one_try_exact`, Lean):** $V^*(\mu, \sigma, n) = \max\!\big(n c,\; n G^*(\mu, \sigma) + h^*(\mu, \sigma)\big)$ with $G^* - c = \mathbb{E}[(\theta - c)_+]$ and $h^* = -\mathbb{E}[(c - \theta)_+]$ **both free of $n$**. Learning $G^* - c = \mathbb{E}[Y_2 - \Delta]$ on $n_{\text{short}} = 2$ lives determines $V^*$ **exactly for every $n_{\text{long}} \ge 2$**.
2. **Noisy Gaussian options ($\theta \sim \mathcal{N}(\mu, \sigma^2)$, obs noise $\tau > 0$, `noisy_gaussian_scaling_invariance`, Lean; cf. Brezzi & Lai 2002 / Chick & Gans 2009):** Under Brownian time-pay rescaling $(n, \sigma, \Delta, \tau) \mapsto (s^2 n,\; \sigma/s,\; \Delta/s,\; \tau)$, both dimensionless ratios **$u = \frac{\mu - c}{\sigma}$** (z-score) and **$\rho = \frac{n \sigma^2}{\tau^2}$** (horizon divided by prior learning time $m_0 = \tau^2/\sigma^2$) are **identically invariant** (`noisy_gaussian_scaling_invariance`, Lean), and the **continuous-time Brownian limit** satisfies $\frac{V^* - n c}{n \sigma} = \Psi(u, \rho)$. **Correction (lead, 465):** Exact transfer of $V$ at equal $\rho$ holds only in the continuous-time limit ($n \to \infty$), NOT for small whole-row counts $n$ (at $\rho = 10, u = -0.3$, scaled gain is $0, 0, .113, .165, .171, .173$ for $n = 1, 2, 5, 20, 80, 200$ due to finite per-row step $\sigma^2/\tau^2 = \rho/n$, i.e. $O(1/n)$ discretization error). Extrapolating to $\rho_{\text{long}} \gg \rho_{\max,\text{short}}$ also faces the slow $\sqrt{2\ln \rho}$ boundary shift (hand).

### 4. Lean vs Hand
- **Proved in Lean (`ShortToLongWorth.lean`, zero sorries, standard axioms):** `zero_init_absorbing_lock`, `put_call_parity_finite`, `bernoulli_cascade_unlock`, `forced_tries_lock_event`, `margin_quadratic_regret_area`, `short_to_long_one_try_exact`, `noisy_gaussian_scaling_invariance`.
- **By hand:** Exogenous OLS $O(d/N)$ variance under selection $\mu_k > \hat{\mu}_N$, minimax $1/\sqrt{N}$ / nonparametric $N^{-4/7}$ rates, and continuous-time Brownian reduction / discrete $O(1/n)$ error / $\sqrt{2\ln\rho}$ tail.


---

## 38. One Connected Linear-Gaussian Life — Shared Directions, Spread Mis-Scaling, and Minimal Connected Failures (`dc8c23e4`, Theory Only)

**Setting:** One life of length $T$, unknown linear-Gaussian weights $\theta \in \mathbb{R}^d$, Gaussian belief $(m_t, S_t)$ updated by exact Bayes (noise variance $\tau^2$), act $a$ at place $x_t$ has feature $\phi_a = \phi(x_t, a)$ (mean $\phi_a^\top m_t$, spread $\sigma_a = \sqrt{\phi_a^\top S_t \phi_a}$). One worth over $(x, m, S)$, zero start, learnt only from lived pay, greedy act.

**Guesses (stated before proof):**
1. An **unexplained feature direction** (principal direction of $S_t$, weighted by future usage $M_{\text{fut}}$) plays the part of an option; the worth must read $(\Delta_a, \sigma_a)$ **plus** shared-feature leverage / effective horizon $n_{\text{eff}}(a)$ (and relative variance $(\phi_a - \phi_{a'})^\top S_t (\phi_a - \phi_{a'})$ across co-occurring acts). Large-$S$ lessons carry to small-$S$ when $d \gg 1$ directions traverse overlapping $(u, \rho)$ scales; when $d = O(1)$ (few directions), $S$ shrinks once and it is 448 again.
2. Self-levelling **survives** a common factor $\alpha$ ONLY if $(S_0, \tau^2) \mapsto (\alpha^2 S_0, \alpha^2 \tau^2)$ scale together (or readout $\tilde{\sigma} = \alpha\sigma$ alone with exact $m_t$) under an unregularized scale-invariant critic; it **BREAKS** if $S_0$ alone is scaled by $\alpha^2$ (fixed $\tau^2 > 0$, breaks on row 1!) OR if spread error is anisotropic across directions ($\alpha_1 \ne \alpha_2$).
3. Smallest connected bodies where 465's local $(\Delta_a, \sigma_a, T-t)$ fails though separate options succeed: (a) **Dead-end vs Hub** ($d = 2$ types, $f = 0$ vs $f = 1$, $\tau = 0$); (b) **1-context correlated acts** ($\phi_1 = \phi_2$ with offset $\delta$, huge marginal spread $v > 0$, zero relative spread).

### 1. What Plays the Part of the Option, Minimal Numbers, and When It Is 448 Again (`leverage_effective_horizon`, Lean + hand)
- **What plays the option:** An unexplained feature direction of $S_t$. Taking $\phi_a$ shrinks the variance of any future act $\phi'$ by $\frac{(\phi'^\top S_t \phi_a)^2}{\tau^2 + \phi_a^\top S_t \phi_a}$. Averaging over future features ($M_{\text{fut}} = \mathbb{E}_{\text{fut}}[\phi' \phi'^\top]$) defines the **shared-feature leverage** and **effective remaining horizon**:
  $$\kappa_a := \frac{\phi_a^\top S_t M_{\text{fut}} S_t \phi_a}{\tau^2 + \phi_a^\top S_t \phi_a}, \qquad n_{\text{eff}}(a) := (T - t)\,\frac{\phi_a^\top S_t M_{\text{fut}} S_t \phi_a}{(\phi_a^\top S_t \phi_a)^2}.$$
  On orthogonal directions ($S = \operatorname{diag}(v_j)$, $M_{\text{fut}} = \operatorname{diag}(f_j)$), `leverage_effective_horizon` (Lean) proves $n_{\text{eff}}(e_j) = f_j (T - t)$ — recovering 465's exact option horizon $n$ and separating a hub ($f = 1$) from a dead end ($f = 0$) at equal $v$.
- **Minimal numbers the worth must read:** (i) centered mean gap $\Delta_a = \phi_a^\top m_t - c_t$ (or $u_a = \Delta_a / \sigma_a$), (ii) own spread $\sigma_a$ (and pairwise **relative spread** $\sqrt{(\phi_a - \phi_{a'})^\top S_t (\phi_a - \phi_{a'})}$ when multiple acts share features!), (iii) effective remaining horizon $n_{\text{eff}}(a)$ (or dimensionless $\rho_a = n_{\text{eff}}(a)\,\sigma_a^2 / \tau^2$ and step $\sigma_a^2/\tau^2$).
- **When large-$S$ carries to small-$S$ vs 448 again:** The effective count of recurring "options" in one connected life is the number of independent unknown directions $d$ (total log-det gain is $O(d \log T)$). When $d \gg 1$ with varying visit rates, early-visited directions sweep from large $S$ to small $S$ (covering $(u, \rho)$ while $T - t$ is still large) and teach the worth for slower/later directions (carrying via $(u, \rho)$ up to 465's $O(1/n_{\text{eff}})$ discretization). When $d = O(1)$ (e.g. $d = 1$ or isotropic $S_t \propto I$), $S_t$ only shrinks **once** over the whole life: by the time early large-$S$ outcomes return, no comparable uncertain direction remains, so it is **448 again**.

### 2. Self-Levelling Under Wrong Spreads: Proved for Joint Common Factor, Broken Otherwise (`ConnectedLifeWorth.lean`: 2–4)
- **Survives (Proved — `common_factor_joint_scaling_exact`, Lean):** If $(S_0, \tau^2) \mapsto (\alpha^2 S_0, \alpha^2 \tau^2)$ scale by a common factor $\alpha > 0$ (or readout $\tilde{\sigma}_t = \alpha \sigma_t$ alone with exact $m_t$), the Kalman gain $\tilde{K}_t = K_t$, posterior mean $\tilde{m}_t = m_t$, variance ratio $\tilde{S}_t = \alpha^2 S_t$, and $\tilde{\rho}_t = \rho_t$ are **identically invariant**. In any scale-invariant unregularized critic class, $\tilde{f}^*(\Delta, \tilde{\sigma}, n) = \hat{f}^*(\Delta, \alpha^{-1}\tilde{\sigma}, n)$ produces **bit-for-bit identical acts and regret** for every $\alpha > 0$. *(Caveat: fixed $\ell_2$ ridge $\lambda \|\beta\|^2$ or fixed-step GD without scale normalization breaks exact finite-step invariance by $\alpha^2$.)*
- **Break 1 — Common factor on $S_0$ alone, fixed $\tau^2 > 0$ (`common_factor_S_only_breaks_row1`, Lean):** Setting $\tilde{S}_0 = \alpha^2 S_0$ ($\alpha \ne 1$) with fixed $\tau^2 > 0$ breaks on **row 1**: (a) Kalman gain $\tilde{K}_0 \ne K_0$ distorts $\tilde{m}_1$ (for overconfident $\alpha \ll 1$, $\tilde{m}_1$ barely moves after a good try, killing lived pay so the critic stops trying!); (b) the variance ratio $\tilde{v}_1 / v_1 = \alpha^2 \frac{\tau^2 + v_0}{\tau^2 + \alpha^2 v_0} \ne \alpha^2$ drifts from $\alpha^2$ at $t = 0$ toward $1$ at large $t$, so it is **no longer a common factor** after row 1!
- **Break 2 — Anisotropic spread error (`anisotropic_spread_error_floor`, Lean):** Real approximate beliefs (diagonal / low-rank / stale $S$) mis-scale directions by unequal factors $\alpha_1 \ne \alpha_2$. With two equally likely directions sharing reported $(\Delta = -1/4, \tilde{\sigma} = 1, n = 2)$ against safe $0$ — dir 1 truly certain ($\sigma_1 = 0$, try loss $-1/4$) vs dir 2 truly uncertain (upside $+1/2$, net $+1/4$) — EVERY pooled worth over $(\Delta, \tilde{\sigma}, n)$ loses **$1/8$ per decision** whether it tries or skips both.

### 3. Smallest Connected Bodies Where Local Worth Fails Though Separate Options Succeed (`ConnectedLifeWorth.lean`: 5a–5b)
1. **Dead-end vs Hub ($f = 0$ vs $f = 1$, $\tau = 0$, `dead_end_vs_hub_connected_failure`, Lean):** Context A presents fresh dead-end features ($f_A = 0$, $\mu_A > 0$): greedy tries them at $W = 0$, sees **zero** future upside (excess over myopic $= 0$), and fits $W(\Delta, \sigma, T - t) \equiv 0$. Context B presents a hub feature ($f_B = 1$, $\mu_B = -\delta < 0$, $\sigma = 1$, $n$ rows left with $(n-1)g_+ > \delta$): greedy skips it forever and loses $(n - 1)g_+ - \delta = \Omega(T - k)$ (whereas reading $n_{\text{eff}} = f \cdot (T - t)$ separates them cleanly).
2. **Correlated acts in 1 context ($d = 1$ weight $\theta$, $\tau = 0$, `correlated_acts_dominated`, Lean):** Act 1 pays $\theta$, Act 2 pays $\theta - \delta$ ($\delta > 0$). Both have identical marginal spread $v > 0$ (unlike separate options!), yet relative spread $\operatorname{Var}((\phi_1 - \phi_2)^\top \theta) = 0$ and Act 2 has zero exploration value.

### 4. Lean vs Hand
- **Proved in Lean (`ConnectedLifeWorth.lean`, zero sorries, standard axioms):** `leverage_effective_horizon`, `common_factor_joint_scaling_exact`, `common_factor_S_only_breaks_row1`, `anisotropic_spread_error_floor`, `dead_end_vs_hub_connected_failure`, `correlated_acts_dominated`.
- **By hand:** Non-orthogonal leverage formula $\phi_a^\top S_t M_{\text{fut}} S_t \phi_a$, log-det $O(d \log T)$ effective option count, and ridge/step-size scaling caveat.


---

## 39. Post-Write Worth $W(x', b')$, Local-Read Bottleneck, One-Passage 466 Root, and Minimal Agent (`3d14ac29`, Theory Only)

*Conceded drift:* `n_eff / M_fut` is dropped as a feature (analysis only).

**Guesses (stated before proof):**
1. Lead's post-write worth $q(x, b, a) = \mathbb{E}[r + W(x', b') \mid x, b, a]$ **fixes (b)** unconditionally for any $W$ (when $\phi_1 = \phi_2$), **and fixes (a)** when some hub acts have $\mu_+ > c$ — **PROVIDED** $q$ integrates over the random post-write mean $m'$ (plugging in deterministic $(m, S')$ reverses Blackwell's sign on finite-horizon $V^*$!). Without a hub trigger ($\mu_{\text{hub}} < 0$), dead-end tries still leave the hub locked.
2. Local-only $W$ misses cross-place belief updates whenever **even one** intermediate place $x_1$ has local features orthogonal to the updated direction: the recursion is severed completely.
3. On a one-passage shrinking-$S_t$ chain (non-stationary), 466's RLS-TD root is exact when noiseless and realizable, **but** its denominator $A_n = \sum x_t(x_t - x_{t+1}) \le x_0^2 = O(1)$ collapses, causing noise variance to **diverge as $\Omega(\log n)$** when $x_t = 1/\sqrt{t+1}$ (and when misspecified, weighting early large-$S$ rows instead of future small-$S$ rows).

### 1. Audit of Lead's Rival Claim: (b), (a), and the Mean Plug-In Trap (`PostWriteWorth.lean`: 1–3)
- **(b) Proved (`post_write_fixes_correlated_acts`, Lean):** Two acts sharing $\phi_1 = \phi_2$ and landing $x'$ with known offset $\delta$ induce the **exact same** post-write belief distribution $(m', S')$, so $\mathbb{E}[W(x', b') \mid a=1] = \mathbb{E}[W(x', b') \mid a=2]$ and $q_1 - q_2 = \delta$ for **any** $W$. *(Only if $\phi_2 = c\phi_1$ with $c \ne 1$ do their $S'$ differ, in which case information genuinely differs.)*
- **(a) Works with hub trigger, locks without it, AND requires integrating over $m'$ (`mean_plugin_sign_reversal`, `dead_end_no_hub_trigger_lock`, Lean):**
  - At $x_{\text{dead}} \to x_{\text{hub}}$, trying the dead-end act shrinks $v_{\text{dead}}$ without touching $v_{\text{hub}}$, so $W(x_{\text{hub}}, b')$ is identical across dead-end acts (no false bonus at dead ends).
  - With **465's hub trigger** (some hub acts $\mu_{\text{hub}, +} > 0$), hub tries land back at $x_{\text{hub}}$ with $v' = 0$ and random $m' = \theta_{\text{hub}}$, teaching convex $W(x_{\text{hub}}, m', 0) = (n-1)\max(0, m')$ and cascading to $\mu_{\text{hub}} < 0$ via $\mathbb{E}_{m'}[W(x_{\text{hub}}, m', 0)]$.
  - **Without a hub trigger** ($\mu_{\text{hub}} = -\delta < 0$ for all hub acts), `dead_end_no_hub_trigger_lock` (Lean) shows $W_{\text{dead}} = \mu_A$, $W_{\text{hub}} = 0$ has **exact zero Bellman residual** on every lived row, leaving the hub locked forever.
  - **Crucial sign check (`mean_plugin_sign_reversal`, Lean):** For finite-horizon $V^*(m, v, n-1)$ (which is **increasing** in $v$ by Blackwell!), plugging in the deterministic mean landing $(m' = \mu, v' = 0)$ gives $\mu + V^*(\mu, 0, n-1) = \mu < 0 \le V^*(\mu, \sigma, n-1)$, **punishing learning for every $\mu < 0$**! Either $q$ must **average over random $m' \sim \mathcal{N}(m, S - S')$**, OR $W$ must be average-pay $h$ (subtracting martingale $n G^*$ so $h^*$ is decreasing in $v$, as in 352).

### 2. Local-Read Bottleneck (`local_read_severs_3place_recursion`, Lean)
Local-only $W(x, \text{local}(x, b))$ suffices only under 1-step Markov sufficiency (next place's acts already span the updated direction). Smallest break: **3-place chain $x_0 \to x_1 \to x_2$** with fair $\theta = \pm 1$: at $x_0$, `probe` pays $-\delta$ ($\delta \in (0, 1)$) and reveals $\theta$ ($S: 1 \to 0$); `skip` pays $0$ ($S = 1$). Both land at unrelated intermediate place $x_1$ whose local acts have $\phi = 0$ (identical local input `(0, 0)` for $S = 0$ and $S = 1$), then land at $x_2$ paying $|\theta| = 1$ if known vs $0$ if unknown. Every local-only $W_1$ at $x_1$ gives $q_{\text{probe}} - q_{\text{skip}} = -\delta < 0$, **severing the recursion completely** and losing $1 - \delta$ per episode (same mechanism as item 207).

### 3. Meaning of 466's Exact Root on One Non-Stationary Passage (`PostWriteWorth.lean`: 5a–5b)
- **Noiseless realizable (`one_passage_noiseless_root_exact`, Lean):** If $W^*(x_t) = w^{*\top} x_t$ with zero noise, $b_n / A_n = w^*$ is exact on one passage — no stationarity needed.
- **Noisy one-passage divergence (`one_passage_rls_td_denom_bounded`, `one_passage_rls_td_var_lower`, Lean):** On ANY monotonically shrinking passage $x_0 \ge x_1 \ge \dots \ge x_n \ge 0$ (no return!), the denominator $A_n = \sum_{t=0}^{n-1} x_t(x_t - x_{t+1}) \le x_0^2 = O(1)$ is **uniformly bounded for all $n$**! Under noise variance $\sigma_\varepsilon^2$, $\operatorname{Var}(w_n - w^*) \ge \frac{\sigma_\varepsilon^2}{x_0^4} \sum_{t=0}^{n-1} x_t^2$, which **diverges as $\Omega(\log n)$** for $x_t = 1/\sqrt{t+1}$ (posterior std)! Recurrence (jumping $x_t$ back up across fresh options/directions) is what makes $A_n = \Omega(N)$ grow and $\operatorname{Var} = O(1/N) \to 0$. Under misspecification, 466's root is the Galerkin projection weighted by the **past** one-passage visit measure (large past $S_t$), not future small $S_t$.

### 4. Smallest Complete Agent Supported (10 Lines: `derived / chosen / unknown`)
1. **State:** `(x, β)` — current observation `x` plus carried belief `β` of room `B` (**derived**: 455/463; budget `B` **chosen**).
2. **Pre-write belief:** exact Bayes update `(β, x, a, r, x') → b_pre` (**derived**: 459/463 — start from Bayes, never from nothing).
3. **Write (drop):** pick `β' ∈ P_B(b_pre)` maximizing `<b_pre, V_B(·; x', β')>` holding `b_pre` fixed (**derived**: 455/461/463; family `P_B` **chosen**; Lloyd co-adaptation gap **unknown**).
4. **Worth target:** per-setting small-memory continuation `V_B(ω; x, β)` (or average-pay `(G_B, h_B)`) (**derived**: 461/463 — must be `V_B` of THIS memory; scalar reduction for learnt writes **unknown**).
5. **Worth features:** local act reads PLUS non-local carried belief summary (**derived** need via 3-place break; how to learn the non-local summary without hand features is **unknown**).
6. **Worth update:** 466 RLS-TD / belief-push root on lived rows, no learning rate (**derived** for fixed recurring linear continuation; moving greedy max / nonlinear net / one-passage shrinking `S` **unknown**).
7. **Act:** greedy `argmax_a q(x, β, a)`, where `q(x, β, a)` is regressed on lived `r + W(x', β')` at lived rows — never drawing or integrating `m'` from the belief, and never plugging deterministic `(m, S')` into finite-horizon `V*` (**derived**: lived-row regression averages over arrived `m'` without model rollouts; no bonus/noise). *(Amended per lead, 468.)*
8. **Cold start:** natural diversity of options/directions with `μ_+ > c` + cross-mean sharing triggering 465's put-call cascade (**chosen** body assumption; locks if all priors sit below safe).
9. **Spread calibration:** jointly learned `(S_0, τ²)` (e.g. 354/360) (**derived**: 467 — `S_0`-only or anisotropic spread errors break self-levelling).
10. **Open core:** (i) learnt non-local belief summary for `V_B`, (ii) stable rate-free worth update under moving greedy max without 460 locks / 462 branch explosion, (iii) escaping 463's Lloyd trap.

### 5. Lean vs Hand
- **Proved in Lean (`PostWriteWorth.lean`, zero sorries, standard axioms):** `post_write_fixes_correlated_acts`, `mean_plugin_sign_reversal`, `dead_end_no_hub_trigger_lock`, `local_read_severs_3place_recursion`, `one_passage_noiseless_root_exact`, `one_passage_rls_td_denom_bounded`, `one_passage_rls_td_var_lower`.
- **By hand:** Average-pay $h$ sign contrast with finite-horizon $V^*$, $\Omega(\log n)$ harmonic sum for $x_t = 1/\sqrt{t+1}$, and past-visit weighting under misspecification.


---

## 40. Use-Weighted Worth $W(x, b) = \sum_j u_j(x)\,h(b_j)$ and Basis-Free Trace Form (`452ef7e7`, Theory Only)

**Proposed form:** $W(x, b) = \sum_j u_j(x)\,h(b_j)$ with one shared $h$ and $u(x) = \text{use here} + u(\text{next})$ learnt on lived rows (or basis-free quadratic $W_{\text{quad}}(x, m, S) = w_0(x) + w_1 v(x)^\top m + w_2 m^\top U(x) m + w_3 \operatorname{tr}(U(x) S)$ with $U(x) = \phi\phi^\top + \mathbb{E}[U(x')]$).

**Guesses (stated before proof):**
1. Exact ONLY under decoupled single-direction acts, independent belief $S$, belief-independent use $u$, and linearity in $u$ (asymptotic rate $G^*$ or smooth quadratic control — misses $O(1)$ learning cost $h^*$ and coupled acts). When use depends on belief (steering to what was learnt), it undervalues learning by factor $K$ on a $K$-branch fork (or 100% if $u_1 = 0$).
2. The basis-free trace needs the linear term $v(x)^\top m$ too; against a general $h$ on kinked discrete switching (where true value $\propto \sigma$, not $\sigma^2$), $\operatorname{tr}(U S)$ loses by factor $1/\sigma$ as $S$ shrinks, conflates rank-1 vs rank-$d$ by $\sqrt{d}$ (fixed basis-free by nuclear norm $\operatorname{tr}((U^{1/2} S U^{1/2})^{1/2})$), and suffers negative-tail blow-up from global $m^\top U m$.
3. Jointly fitting $u \cdot h$ from lived pay locks at $(u=0, h=0)$ (product trap); learning $u$ from lived use alone eliminates the optimization product trap, but leaves 465's cold-start and belief-dependent-use acting locks.
4. For $W_{\text{quad}}$, the drop price IS $(w_2 - w_3)\operatorname{tr}(U(x)\Delta S)$ — matching 461's full-memory Gaussian price — **but** as an additive full-memory drop price it breaks by up to 100% on 461's Slot Life, drops XOR's key bit $Z$ ($u_Z = 0$), and invites wishful writing unless drops hold $m' = m_{\text{pre}}$ fixed.

### 1. Exactness and Belief-Dependent Use Breaks (`UseWeightedWorth.lean`: 1–2)
- **When exact:** Requires FOUR conditions, not two: (i) belief-independent future use $u_j(x)$, (ii) independence under $b$ ($S$ diagonal), (iii) **decoupled single-direction acts** — even with independent fair $\theta_1, \theta_2 \in \{\pm 1\}$ and $u = 1$, a coupled act $\max(0, \theta_1 + \theta_2)$ has expectation $1/2 < 1 = \mathbb{E}[\max(0,\theta_1)] + \mathbb{E}[\max(0,\theta_2)]$ (`coupled_act_breaks_additivity`, Lean), and (iv) **linearity in $u_j$** (exact for smooth quadratic control $\frac{1}{2}\theta_j^2$ or asymptotic rate $n G^*(b_j)$; misses the $O(1)$ learning cost $h^*$ and finite-$n$ threshold kink of 465).
- **When use depends on the belief (`belief_dependent_use_breaks`, Lean):** On a $K$-branch fork ($1$ good branch paying $+1$, $K-1$ paying $0$, $n$ rows), true optimal steers to the good branch (pay $n$). Under uniform pre-learning use $u_j = n/K$, belief-independent $u$ values learning at $n/K$ (**factor-$K$ undervaluation**, loss $n(1 - 1/K)$). Under a current policy never visiting branch 1 ($u_1 = 0$), it gives **$0$** value to learning branch 1 (**100% loss**). In general, the gap is $\sum_j (u_j^*(x, b) - u_j(x)) h(b_j)$ plus coupling error.

### 2. Basis-Free Trace `tr(U S)` + `m' U m` vs General $h$ (`UseWeightedWorth.lean`: 3a–3c)
First, a basis-free quadratic worth MUST include the linear use term $w_1 v(x)^\top m$ ($v(x) = \phi + \mathbb{E}[v(x')]$); without it, $W_{\text{quad}}$ is even in $m$ and cannot tell $+m$ from $-m$ against safe $c = 0$. Even with $v(x)^\top m$, quadratic $h$ is exact ONLY for smooth quadratic control ($\propto \theta^2$); on kinked discrete switching (like 465, where option value $\propto \sigma = \sqrt{v}$, hidden in 465 only because $\sigma \equiv 1$ was fixed!), it fails in THREE ways:
1. **Shrinking-$S$ scale error (`trace_scale_mismatch`, Lean):** Fitted at $\sigma = 1$, $c_0 \sigma^2$ underpredicts $c_0 \sigma$ at small $\sigma$ by factor **$1/\sigma$**, shutting off late exploration.
2. **Rank-1 vs rank-$d$ trace conflation (`trace_conflates_rank1_and_rankd`, Lean):** $S_1 = \operatorname{diag}(1, 0, \dots, 0)$ and $S_2 = \frac{1}{d} I_d$ ($d = k^2$) have identical $\operatorname{tr}(I_d S) = 1$, yet kinked option value $\propto \sum \sqrt{\lambda_j(U S)}$ is **$k = \sqrt{d}$ times larger** on $S_2$. Replacing $\operatorname{tr}(U S)$ by the **basis-free nuclear norm** $\operatorname{tr}((U^{1/2} S U^{1/2})^{1/2}) = \sum \sqrt{\lambda_j(U S)}$ fixes both (1) and (2) with zero hand-chosen basis!
3. **Negative-tail blow-up (`quadratic_negative_tail_blowup`, Lean):** Any $a + b\mu + c\mu^2$ ($c > 0$) exceeds $1$ for sufficiently negative $\mu$, falsely exploring terrible acts (unseen in 465 because $\mu \sim \mathcal{N}(-0.7, 0.6)$ stayed near $0$).

### 3. Identifiability and Product Traps (`product_trap_and_use_escape`, Lean)
- Fitting $u \cdot h$ jointly from lived pay locks at $(u = 0, h = 0)$ (both $\partial_u \mathcal{L} = (uh-y)h$ and $\partial_h \mathcal{L} = (uh-y)u$ vanish identically for any $y \ne 0$, plus $(\lambda u, \lambda^{-1} h)$ scale ambiguity).
- Learning $u$ (or $U$) from **lived use alone** (`use here = φ φ' ≠ 0`) sets $u > 0$ on row 1, fixes the scale, and makes fitting $h$ a convex linear regression with $\partial_h \mathcal{L}(u_0, 0) = -y u_0 \ne 0$ — **completely removing the optimization product trap**. However, two **acting** locks stay: 465's cold-start lock (if all $\mu < c$, risky features stay unvisited so $u = 0$) and Q1's unvisited-branch lock ($u_1 = 0$ stays $0$ forever).

### 4. Does Dropping (463) Read the Same $u$? (`UseWeightedWorth.lean`: 5–6)
- **Matches 461's full-memory Gaussian price (`quad_drop_price_matches_461`, Lean):** Under $W_{\text{quad}}$, a mean-preserving drop ($\Delta S = S_{\text{hon}} - S_{\text{pre}} = \operatorname{Cov}(m_{\text{pre}} \mid Z)$) cancels $w_1 v^\top m$ and costs **exactly $(w_2 - w_3)\,\operatorname{tr}(U(x)\,\Delta S)$** — literally 461's heat-equation price with $U(x)$ as weight matrix! (If drops are restricted to covariance inflation $\Delta S \succeq 0$ at fixed $m' = m_{\text{pre}}$, it is also immune to wishful writing; otherwise maximizing scalar $W(x, \beta')$ over $m'$ invites wishful writing.)
- **Fails as 463's small-memory drop price (`additive_drop_breaks_slot_and_xor`, Lean):** (a) **Slot Life (461):** additive $u_j \Delta h_j$ ignores room opportunity cost across directions ($1 \cdot \frac{1}{4(L+1)} < 1 \cdot \frac{1}{4}$), holding $A$ and losing $1 - \frac{L+1}{K} \to 100\%$ of optimal 1-bit gain; (b) **XOR:** key bit $Z$ is never paid directly ($u_Z = 0$), so $u_Z \Delta h_Z = 0$ drops $Z$ as free and loses $(T-2)/4$; (c) **Fork:** unvisited branch ($u_1 = 0$) is dropped as free even when worth $+n$.

### 5. Lean vs Hand
- **Proved in Lean (`UseWeightedWorth.lean`, zero sorries, standard axioms):** `belief_dependent_use_breaks`, `coupled_act_breaks_additivity`, `trace_scale_mismatch`, `trace_conflates_rank1_and_rankd`, `quadratic_negative_tail_blowup`, `product_trap_and_use_escape`, `quad_drop_price_matches_461`, `additive_drop_breaks_slot_and_xor`.
- **By hand:** Exactness conditions (i)–(iv) and $O(1)$ learning-cost gap, basis-free nuclear norm $\operatorname{tr}((U^{1/2} S U^{1/2})^{1/2})$, and covariance-only drop immunity to wishful writing.


---

## 41. Worth Reading Its Own Fixed-Continuation Spread `Cov(w^π)` (`dd7a009a`, Theory Only)

**Proposed form:** Using 466's fixed-continuation covariance $\operatorname{Cov}(w^\pi) \approx (v^\top \Psi v)(I - P_\pi)^{-1} C (I - P_\pi)^{-\top}$, read joint act covariance $K_x(a, a') = f(x, a)^\top \operatorname{Cov}(w^\pi) f(x, a')$ across acts open at $x$; apply one learnt function of `(mean gaps, gap spread, time left)` fitted only to lived pay.

**Guesses (stated before proof):**
1. **Structural depth limit = strictly ONE switch of acts (at $x$ itself):** unlimited temporal depth along *distinct* fixed trajectories, but whenever two acts at $x$ return to the same next place $x'$, $V^\pi(x')$ **cancels identically** in $Q^\pi(x, a_1) - Q^\pi(x, a_2) = r_1 - r_2$ — breaking **3-place chain** AND **Hub vs Dead-end** (as well as 2-step fork, Slot Life, and XOR), while repairing **Correlated acts**, **Coupled acts**, and **1-step committing fork** (with known branch $P$).
2. Moving the greedy policy **does** require re-solving $(I - P_\pi)^{-1}$ on policy flips (469's exact trouble) **plus** a new self-confirming zero-spread rest that needs *zero* misspecification.
3. The spread computation is known (linear Bayesian LSTD / GPTD, Engel, Mannor & Meir 2003, 2005; diagonal bounded by UBE, O'Donoghue et al. 2018; Bayesian Q-learning, Dearden, Friedman & Russell 1998). Learning the correction from lived pay removes hand-set bonus scales / self-levels joint spread scale (467), at the cost of 465's cold start and without curing the 1-switch blind spot.

### 1. Seven-Body Audit & One-Switch Depth Limit (`OwnSpreadWorth.lean`: 1–4)
**Fundamental cancellation (`one_switch_cancellation`, Lean):** Under any fixed continuation $\pi$, if acts $a_1, a_2$ at $x$ share the same next place $x'$, then $Q^\pi(x, a_1) - Q^\pi(x, a_2) = (r_1 + V^\pi(x')) - (r_2 + V^\pi(x')) = r_1 - r_2$. Thus temporal depth is unlimited along *separate* fixed trajectories, but switching depth is **strictly ONE switch (at $x$)**.

| body | status | why (`OwnSpreadWorth.lean` + hand) |
|---|---|---|
| **3-place chain** ($x_0 \to x_1 \to x_2$) | **NOT repaired** | `probe` ($-\delta$) and `skip` ($0$) both land at $x_1$, so $V^\pi(x_1)$ cancels identically in the gap: gap $= -\delta$, **spread $= 0$** regardless of $M\theta$ at $x_2$ (`cancellation_four_bodies`, Lean). (Even at $x_1$, $V^\pi(x_1)$ has $0$ spread if $\pi(x_2) = \text{safe}$.) |
| **Dead end vs Hub** ($f=0$ vs $f=1$) | **NOT repaired** | At Hub, both `risky` and `safe` return to $x_{\text{hub}}$ under fixed $\pi$: under $\pi=\text{risky}$, $n\theta - (n-1)\theta = \theta$; under $\pi=\text{safe}$, $\theta - 0 = \theta$. Gap spread $= v$ (1-step only!) is **identical to Dead end** for EVERY fixed $\pi$ (`cancellation_four_bodies`, Lean). |
| **Correlated acts** ($\theta$ vs $\theta - \delta$) | **REPAIRED** | $Q^\pi(1) - Q^\pi(2) = \delta$ identically; gap spread $= 0$ via $K_x(1,1)+K_x(2,2)-2K_x(1,2)=0$ (`cancellation_four_bodies`, Lean). |
| **Coupled act** ($\theta_1 + \theta_2$) | **REPAIRED** | Feature $f = (1, 1)$ yields exact joint variance $v_1 + v_2$ (`coupled_act_exact_variance`, Lean). |
| **Fork** (1-step committing vs 2-step / returning) | **1-step committing REPAIRED** (if branch $P$ known); **returning & 2-step NOT** | Committing fork has separate occupancies $n\theta_1$ vs $n\theta_2$, giving exact gap variance $n^2(v_1 + v_2)$ (`fork_one_step_vs_two_step`, Lean). Returning fork cancels to 1-step $\theta_1 - \theta_2$. 2-step fork ($x_0 \to x_L$, $\pi(x_L)=\text{safe}$) has gap $-c$ and **spread $= 0$**, losing $n g_+ - c$ (`fork_one_step_vs_two_step`, Lean). |
| **Slot life** (1-bit room, $A$ vs $B_1..B_K$) | **NOT repaired** | Body law is known ($\operatorname{Cov}(w) = 0$), so every gap has spread $0$; room competition is a memory-write DP, not parameter uncertainty (`slot_life_zero_spread`, Lean). |
| **XOR** ($Z$, $\theta \oplus Z$, act) | **NOT repaired** | Fixed $\pi$ at row 2 cancels identically at write 0 (gap $= 0$, spread $= 0$, `cancellation_four_bodies`, Lean); value is a 2-step nonlinear interaction + row-2 switch. |

### 2. Moving Greedy Continuation: 469 Again + Self-Confirming Zero-Spread Lock (`fork_one_step_vs_two_step`, Lean)
- **Re-solving cost (469 again):** Every flip of $\pi$ changes $P_\pi$ inside $(I - P_\pi)^{-1} C (I - P_\pi)^{-\top}$. One landing flip is a rank-1 Sherman-Morrison update ($O(d^2)$), but one new row can flip all past landings simultaneously, requiring $O(d^3)$ re-inversion and stored rows to rebuild $P_\pi$ — **469's exact fixed-memory obstruction**, amplified quadratically by $\|(I - P_\pi)^{-1}\|^2$.
- **New stronger lock (`fork_one_step_vs_two_step`, Lean):** Even with **ZERO misspecification** in $w^\pi$, in the 2-step fork if $\pi(x_L) = \text{safe}$ then $Q^\pi(x_0, L) = 0$ has spread $0$, so any learnt correction with $\text{corr}(-c, 0) \le 0$ keeps $\pi(x_0) = R$ and $\pi(x_L) = \text{safe}$ as an exact **self-confirming zero-spread rest**!

### 3. Known Methods (Checked) vs Learning Spread Use From Pay
- **Known (checked):** Computing posterior mean and joint act covariance $K_x(a, a')$ for a fixed $\pi$ is linear **Bayesian LSTD / GPTD–GPSARSA** — Engel, Mannor & Meir (2005), *"Reinforcement Learning with Gaussian Processes"*, ICML 2005 (and 2003); propagating fixed-$\pi$ return variance backward is the **Uncertainty Bellman Equation (UBE)** — O'Donoghue, Osband, Munos & Mnih (2018), *"The Uncertainty Bellman Equation and Exploration"*, ICML 2018 (acting via Thompson sampling / UCB); myopic 1-switch VoI from Q-posteriors is **Bayesian Q-learning** — Dearden, Friedman & Russell (1998), AAAI 1998.
- **What differs when spread use is LEARNT from lived pay:** Eliminates hand-tuned bonus constants and self-levels joint $(S_0, \tau^2)$ scale errors (467) without drawing sampled $Q$'s; **costs** 465's cold-start requirement ($\mu_+ > c$ diversity) and **cannot** cure the 1-switch blind spot because the spread input itself is already $0$ (or 1-step only) whenever acts rejoin under fixed $\pi$.

### 4. Lean vs Hand
- **Proved in Lean (`OwnSpreadWorth.lean`, zero sorries, standard axioms):** `one_switch_cancellation`, `cancellation_four_bodies`, `coupled_act_exact_variance`, `fork_one_step_vs_two_step`, `slot_life_zero_spread`.
- **By hand:** Temporal vs switching depth characterization, $O(d^2)$ vs $O(d^3)$ re-solve cost / $\|(I - P_\pi)^{-1}\|^2$ amplification, and comparison against GPTD / UBE / Bayesian Q-learning.


---

## 42. Symmetry and Belief Orbits: Invariance of $V, q, V_B$, $O(d)$ Invariants, and Approximate Symmetry (`392673bf`, Theory Only)

**Guesses (stated before proof):**
1. Exact symmetry invariance holds for finite-horizon $V^*, q^*$, and optimal small-memory $V_B^{\text{opt}}$ (and 463's vector DP $V_B^{(i)}$ given equivariant tie-breaking).
2. Replacing beliefs by orbits replaces raw dimension $d_{\text{raw}}$ by orbit dimension $d_{\text{orb}}$ in 445/446/450/465; orbits are small when $G$ is large (e.g. $S_K$ or $O(d)$ with low-rank $S$ or exchangeable eigen-directions — note $S/O(d)$ alone still has dimension $d$!).
3. By Weyl's FFT for $O(d)$, invariants of $(\Phi, m, S)$ require **all** matrix powers $\phi_i^\top S^r \phi_j$, $\phi_i^\top S^r m$, $m^\top S^r m$, $\operatorname{tr}(S^r)$ (equivalently unordered spectral tokens $\{(\lambda_j, m_j, \phi_{\cdot, j})/\pm\}$) over ALL relevant future features $\Phi$. Invariance is forced; attention is one choice (1-layer dot-product attention misses coupled interactions). All 6 bodies pass *representationally* (nothing dropped), though symmetry alone does not create recurrence on asymmetric single-unknown bodies or cold-start exploration.
4. Likelihood ratio in $[1-\varepsilon, 1+\varepsilon]$ bounds value gap by $\frac{\varepsilon}{2} S_{\max}$, acting regret by $\varepsilon S_{\max}$ (tight $\Theta(\varepsilon S_{\max})$), and is preserved uniformly under arbitrary Bayes updates in $[\frac{1-\varepsilon}{1+\varepsilon}, \frac{1+\varepsilon}{1-\varepsilon}]$.

### 1. Exact Symmetry Invariance of $V, q, V_B$ (`BeliefSymmetry.lean`: 1a–1b)
Let $g \in G$ act bijectively on $(\Omega, \mathcal{S}, \mathcal{A}, \mathcal{Y})$ preserving $r$ and $P$ (hence $q_{g\cdot b}$ and $\text{BayesUpdate}$ are $g$-equivariant; prior invariance $g \cdot b_0 = b_0$ is not needed for $V_t^*$ itself, only for lived trajectories to revisit orbits).
- **Full-memory $V^*$ and $q^*$ (`finite_horizon_V_q_symmetry`, Lean):** Backward induction on $n$ steps left gives $V_n^*(g \cdot s, g \cdot b) = V_n^*(s, b)$ and $q_n^*(g \cdot s, g \cdot b, g \cdot a) = q_n^*(s, b, a)$ for all $n, s, b, a$.
- **Small-memory $V_B^{\text{opt}}$ (`small_memory_VB_symmetry`, Lean):** Whenever the $B$-bit policy family $\Pi_B$ is closed under conjugation $\pi \mapsto g \cdot \pi$, $V_B^{\text{opt}}(g \cdot s, g \cdot b) = V_B^{\text{opt}}(s, b)$. *(Caveat for 463's vector DP $V_B^{(i)}$: requires $G$-equivariant tie-breaking / selection among Lloyd fixed points.)*

### 2. Counting Lessons by Orbits (Hand)
Since $V^*, q^*, V_B^{\text{opt}}$ factor through the quotient orbit space $\mathcal{O} = (\mathcal{S} \times \Delta(\Omega))/G$:
- **465 (separate options, $G = S_K$):** $d_{\text{raw}} = \Omega(K)$ collapses to $d_{\text{orb}} = O(1)$ per active option, giving $\Theta(d_{\text{orb}}/N)$ per option ($\Theta(d_{\text{orb}}\log N)$ cumulative).
- **445 / 446 / 450:** $|\mathcal{O}|$ replaces $S$ (`min(T, D_O |O|)`) and $d_{\text{orb}}$ replaces $d_{\text{raw}}$ in $C_{d_{\text{orb}}} D \log(2+DT)$ and $O_{d_{\text{orb}}}(\sqrt{(H+1)T\log T})$.
- **When $\dim(\mathcal{O})$ is small:** $\dim(\mathcal{O}) = \dim(\mathcal{S}\times\Delta) - \dim(G) + \dim(G_{(s,b)})$. Under $O(d)$ ($\dim = d(d-1)/2$), a general symmetric $S$ STILL leaves $\dim(S/O(d)) = d$ eigenvalues (and $2d$ for $(m, S)$!). $\dim(\mathcal{O}) = O((r+k)^2)$ is $d$-free when $S$ is background-plus-rank-$r$ with $k$ active features, or when the $d$ eigen-directions are exchangeable (set of $d$ tokens read by one shared symmetric net).

### 3. Rotation Group $O(d)$ Invariants, Attention, and the Six Bodies (Hand)
- **Complete $O(d)$ invariants (Weyl's First Fundamental Theorem, Weyl 1939/1946):** For isotropic prior $(0, \sigma_0^2 I_d)$ and features $\Phi$, all polynomial $O(d)$-invariants of $(\Phi, m, S)$ are generated by $\phi_i^\top S^r \phi_j$, $\phi_i^\top S^r m$, $m^\top S^r m$, $\operatorname{tr}(S^r)$ ($r = 0..d-1$) — **not** just $r = 0, 1$ (multi-step updates produce $S^2$ chains and $S$'s spectrum). Equivalently, diagonalizing $S = \sum_j \lambda_j u_j u_j^\top$ yields the unordered set of sign-invariant spectral tokens $\{(\lambda_j, m_j, \phi_{\cdot, j})/\pm\}_{j=1}^d$. Importantly, $\Phi$ must include **all reachable future features** (not just local acts at $x$), or 3-place chains still break!
- **Forced vs chosen:** Factoring through the $O(d) \times S_k$ Gram/spectral invariants is **forced**. Attention is **one choice** (DeepSets, 2-IGN / relational GNNs, or spectral nets work too; standard 1-layer dot-product attention is *not* universal for coupled multi-direction interactions without pairwise/multi-layer Gram mixing).
- **Six bodies (fork, 3-place chain, hub, coupled, slot, xor):** **All 6 pass representationally** (exact symmetry drops nothing: hub and dead-end lie in different orbits; 3-place chain keeps $b$ at $x_1$; coupled act has exact Gram invariants; slot and xor preserve bit-flip/permutation symmetries). **Crucial limit:** symmetry does NOT create recurrence on asymmetric single-unknown bodies ($d = 1$ or one isolated hub/chain $\implies$ 448 again), nor cure 465's cold start or 463's Lloyd trap.

### 4. Approximate Symmetry (`BeliefSymmetry.lean`: 2a–2b, 3–4)
If $(1 - \varepsilon) b(\omega) \le (g \cdot b)(\omega) \le (1 + \varepsilon) b(\omega)$ ($\varepsilon \in [0, 1)$) with exact body symmetry and return span $\le S_{\max}$:
- **Value gap (`approx_symmetry_value_gap`, Lean):** $|V^*(g \cdot s, b) - V^*(s, b)| \le \frac{\varepsilon}{2} S_{\max}$ (since $\operatorname{TV}(g \cdot b, b) \le \varepsilon/2$).
- **Acting regret from sharing (`approx_symmetry_acting_regret`, Lean):** $V^*(g \cdot s, b) - J(g \cdot \pi^*; g \cdot s, b) \le \varepsilon S_{\max}$ (tight at $\frac{\varepsilon}{2} S_{\max}$ on 2 worlds, `approx_symmetry_tight_witness`, Lean) — i.e., $\le \varepsilon$ per row with **no $d$-multiplier**.
- **No compounding under Bayes (`approx_symmetry_bayes_preservation`, Lean):** A prior ratio in $[1-\varepsilon, 1+\varepsilon]$ stays in $[\frac{1-\varepsilon}{1+\varepsilon}, \frac{1+\varepsilon}{1-\varepsilon}]$ after **arbitrary** Bayes updates $L(\omega) \ge 0$ for all $t$!

### 5. Known Theory (Checked) vs New, and Rewritten 10-Line Agent
- **Known (checked):** Invariance in Bayesian decision theory — Blackwell & Girshick (1954), *Theory of Games and Statistical Decisions*; exact/approximate MDP homomorphisms — Ravindran & Barto (2001, 2004 KBCS); $O(d)$ polynomial invariants — Weyl (1939/1946), *The Classical Groups*; exchangeable bandit arms. **New:** Belief-orbit recurrence escaping 448 with $d_{\text{orb}}$ counts (including the $2d$ spectrum caveat for $O(d)$), equivariance of small-memory $V_B$, and uniform Bayes preservation of approximate prior symmetry.
- **Rewritten 10-line minimal agent (line 5 updated with symmetry):**
  1. **State:** `(x, β)`, room `B` (**derived**; `B` **chosen**).
  2. **Pre-write:** exact Bayes `(β, row) → b_pre` (**derived**).
  3. **Write:** `argmax_{β' ∈ P_B} <b_pre, V_B(·; x', β')>`, `P_B` closed under `G` (**derived**; `P_B` **chosen**; Lloyd gap **unknown**).
  4. **Worth target:** per-setting `V_B(ω; x, β)` (**derived**).
  5. **What the worth reads:** `G`-invariant orbit of `(x, β)` — e.g. for `O(d)`, Gram/spectral invariants `{φ_i' S^r φ_j, φ_i' S^r m, m' S^r m, tr(S^r)}` over relevant features (**derived** when `G` known; relational/attention net **chosen**; discovering `G` from one life **unknown**).
  6. **Worth update:** 466 RLS-TD root on lived rows (**derived** fixed recurring linear; moving max / nonlinear / one-passage **unknown**).
  7. **Act:** greedy `argmax_a q(x, β, a)` regressed on lived `r + W(x', β')` (**derived**, 468).
  8. **Cold start:** orbit diversity `μ_+ > c` + sharing (**chosen** body premise).
  9. **Calibration:** jointly learnt `(S_0, τ²)` preserving `G` (**derived**, 467).
  10. **Open core:** discovering unknown `G`, moving-max worth update (460/462/469), escaping 463's Lloyd trap (**unknown**).

### 6. Lean vs Hand
- **Proved in Lean (`BeliefSymmetry.lean`, zero sorries, standard axioms):** `finite_horizon_V_q_symmetry`, `small_memory_VB_symmetry`, `approx_symmetry_value_gap`, `approx_symmetry_acting_regret`, `approx_symmetry_bayes_preservation`, `approx_symmetry_tight_witness`.
- **By hand:** Orbit-dimension counts ($2d$ vs $O((r+k)^2)$), Weyl $O(d)$ generators & spectral tokens, attention non-uniqueness, and 6-body representational vs recurrence split.


---

## 43. Putting Belief Orbits Under Astra's Convex ALP Ceiling $J(Q)$ (`6b2a796a`, Theory Only)

**Objective:** $J(Q) = \frac{1}{n}\sum_{i=1}^n Q_i + \bar{h} \cdot \max_{i=1..n}((TQ)_i - Q_i)$, where $U = Q + h \cdot b(Q)$ satisfies $U \ge T U$ (`alp_ceiling_soundness`, Lean; de Farias & Van Roy 2003 ALP in one scalar).

**Guesses (stated before proof):**
1. Plugging single lived belief landings into the max picks the luckiest epistemic find ($Y_{\max}$): bias $(1-\mu)h$ (Bernoulli, never vanishing with $n$) or $\Theta(h\sigma\sqrt{\ln n})$ (Gaussian, diverging!). Orbit regression repairs this on well-covered finite orbits ($O(h\sqrt{|\mathcal{O}|\ln|\mathcal{O}|/n})$), **but** (a) requires **nonnegative** averaging weights (signed OLS breaks convexity of $J$!), and (b) is still hijacked by any rare orbit ($N_o = 1$) inside the hard $\max$.
2. For an untried act with a free weight at a lived landing, $J$ pushes it **down** ($\le \max_{a_{\text{lived}}} Q$, never up). With shared invariants, the ceiling $U(a_{\text{un}}) \ge Q^*(a_{\text{un}})$ holds iff $a_{\text{un}}$ lies in the lived convex hull (or lived rows uniquely identify $w^*$); therefore **465's cold start is unchanged** (still locks without a $\mu_+ > c$ trigger, though after the trigger $J$ eliminates 460/469 false rests).
3. With drops in $V_B$, **neither** convexity **nor** Lloyd escape holds: 463's per-world write operator $T_B$ is strictly **non-convex** in $V$, and 463's Lloyd trap (`0.73 < 0.776`) has exact zero Bellman residual under $J$ on its lived rows.

### 1. Random Belief Landings, Sample-Max Bias, and Orbit Regression (`ConvexCeilingAudit.lean`: 1–3)
- **Sample-max bias (`sample_max_minimizer_equals_ymax`, Lean):** Even in a deterministic body, epistemic surprise $\xi_i = \hat{T}_i Q^* - (TQ^*)_i$ is $\Theta(h)$ per try. On $n$ i.i.d. tries of one orbit with terminal/safe anchor $b(q) \ge 0$ and $h \ge 2$, $\hat{J}(q) = q + h\max(0, Y_{\max} - q)$ has **unique global minimizer $q = Y_{\max}$**! Thus sample $\hat{J}$ inflates $Q$ to the luckiest find: bias $(1-\mu)h$ on Bernoulli (never shrinking with $n$) and $\Theta(h\sigma\sqrt{2\ln n})$ on Gaussian (diverging with $n$!).
- **Orbit regression (`nonneg_weights_preserve_convexity`, `signed_ols_breaks_convexity`, Lean):** Replacing $\hat{T}_i Q$ by orbit-averaged $\widehat{TQ}_i = \sum_j w_{ij}(r_j + \max_{a'} Q'_j)$:
  1. **Convexity requires $w_{ij} \ge 0$:** Signed OLS weights ($w_{ij} < 0$) turn $\widehat{TQ}_i$ into a difference of convex functions and **strictly break convexity** (`signed_ols_breaks_convexity`, Lean), whereas nonnegative averaging (kernel / histogram / $k$-NN / simplex, cf. 388) preserves convexity (`nonneg_weights_preserve_convexity`, Lean).
  2. **Rate & rare-orbit vulnerability (hand):** On $|\mathcal{O}|$ balanced orbits ($N_o = \Omega(n/|\mathcal{O}|)$), $\max_o (\widehat{TQ}(o) - (TQ)(o)) = O(h\sqrt{|\mathcal{O}|\ln|\mathcal{O}|/n}) \to 0$ (repaired!). **However**, because $J$ takes a hard $\max$ over all lived orbits, even **one** rare orbit ($N_o = 1$) injects an $O(h)$ lucky-find spike back into $b(Q)$ unless the $\max$ drops/downweights thin orbits (a new threshold/choice).

### 2. Untried Acts, Shared-Invariant Ceiling, and Cold Start (`ConvexCeilingAudit.lean`: 4a–4b)
- **What $J$ does to an untried act (`untried_act_pushed_down`, Lean):** An untried act $a_{\text{un}}$ never appears in $\frac{1}{n}\sum Q_i$, and appears in $TQ_i$ ONLY inside $\max_{a'} Q(x'_i, b'_i, a')$ at lived landings. Raising $Q(x'_i, a_{\text{un}})$ above $\max_{a_{\text{lived}}} Q$ strictly raises $J$; lowering it arbitrarily far below $\max_{a_{\text{lived}}} Q$ leaves $J$ unchanged. Thus $J$ pushes untried free acts **down** ($\le q_{\text{lived}}$, never high), and $U(a_{\text{un}})$ can sit arbitrarily below $Q^*(a_{\text{un}})$ at an exact minimizer of $J$ (while at unvisited states $J$ says nothing at all).
- **When shared invariants keep $U(a_{\text{un}}) \ge Q^*(a_{\text{un}})$ (`shared_convex_hull_ceiling_valid`, Lean):** Holds whenever (a) $\phi(a_{\text{un}})$ lies in the **convex hull** of lived features with matching $h$ (and $Q^*$ is linear/concave in $\phi$), OR (b) lived Bellman equations already identify $w = w^*$ uniquely ($b(w^*) = 0$). Fails whenever $\phi(a_{\text{un}})$ has a free component orthogonal to all lived rows (e.g. only safe rows lived $\implies$ $J$ drives $w_{\text{try}} \le w_{\text{safe}}$!).
- **Cold start (465):** **Unchanged** (same as 465). Without natural $\mu_+ > c$ diversity, $J$ has exact minimum at $b(Q) = 0$ with $Q_{\text{try}} \le Q_{\text{safe}}$ and locks forever. **After** 465's trigger spans the orbit features, $J$'s convexity removes 460/469's false rests cleanly.

### 3. Drops in $V_B$: Non-Convexity and Persistence of the Lloyd Trap (`ConvexCeilingAudit.lean`: 5a–5b)
- **Scalar fixed-law code-Q:** Convex in $Q$, but broken by wishful writing (455/463).
- **Per-world scheme (i) (`scheme_i_operator_nonconvex`, Lean):** Even with fixed beliefs $\beta$, $(T_B V)(\omega; s, \beta) = V(\omega; s', \beta^*(V))$ selects $\beta^*$ by the $b_{\text{pre}}$-weighted average, not coordinate $\omega$ — strictly **NON-CONVEX** in $V$ (2-world witness: $(T_B V_1)(1) = (T_B V_2)(1) = 0$, while midpoint gives $(T_B \bar{V})(1) = 2 > 0$!).
- **Lloyd trap persists (`lloyd_trap_zero_residual_under_J`, Lean):** On 463's 3-outcome 3-act 1-bit example, `Q_bad` on the lived rows of $\pi_{\text{bad}}$ (`{0}` with $\beta_0 = 0$, `{1, 2}` with $\beta_1 = 0.70$) achieves **exact zero Bellman residual** ($b(Q_{\text{bad}}) = 0$) at both codes and all 3 writes, making $J(Q_{\text{bad}}) = 0.73$ the exact minimum on $\pi_{\text{bad}}$'s rows (vs optimal $0.776$). Solving $(\pi, Q)$ jointly is bilinear/non-convex because $T_\pi$ depends on the code-meaning distribution $P_\pi(\omega \mid z)$, confirming Lead's guess!

### 4. Lean vs Hand
- **Proved in Lean (`ConvexCeilingAudit.lean`, zero sorries, standard axioms):** `alp_ceiling_soundness`, `sample_max_minimizer_equals_ymax`, `nonneg_weights_preserve_convexity`, `signed_ols_breaks_convexity`, `untried_act_pushed_down`, `shared_convex_hull_ceiling_valid`, `scheme_i_operator_nonconvex`, `lloyd_trap_zero_residual_under_J`.
- **By hand:** Gaussian $\Theta(h\sigma\sqrt{2\ln n})$ sample-max scaling, balanced-orbit $O(h\sqrt{|\mathcal{O}|\ln|\mathcal{O}|/n})$ vs rare-orbit $O(h)$ spike, and bilinear non-convexity of joint $(\pi, Q)$.


---

## 44. Nonnegative Test-Function Ceilings, Width Trade-Off, and the Least to See 463's Drop Trap (`61f9cadc`, Theory Only)

**Relaxed ceiling:** $b_{\mathcal{F}_+}(Q) := \sup_{f \in \mathcal{F}_+} \sum_{i=1}^n f_i (\hat{T}_i Q - Q_i)$ over nonnegative $f$ of pre-find `(place, belief kind, act)` ($\sum f_i = 1$, never looking at the find), $J_{\mathcal{F}_+}(Q) := \frac{1}{n}\sum_i Q_i + \bar{h}\,b_{\mathcal{F}_+}(Q)$. Since $f_i \ge 0$ is pre-find, $J_{\mathcal{F}_+}$ stays **convex in $Q$** and $\xi_i = \hat{T}_i Q - (TQ)_i$ is zero-mean conditional on $f_i$.

**Guesses (stated before proof):**
1. Effective width $W = 1/\|f\|_2^2 \in [1, n]$ trades upward sample-max bias $O(\sigma_{\text{find}}\sqrt{\ln(n/W)/W})$ against rare-row dilution $k_{\text{rare}}/W$. Variance-penalized dual weights recover $W = 1$ automatically where $\sigma_i = 0$ and pool noisy rows, **except** the multiple-testing constant $c \sim \sqrt{2\ln M}$ (or prior residual scale $\tau_0$) still enters from the test family size.
2. In a no-luck body, the find (and post-write mean) is random while known dynamics keep place exact; narrow $f$ still fails late because early lucky finds sit in an unweighted max forever and recurring unknowns (465) arrive fresh.
3. 460 and 469 wrong rests return as soon as global width $W$ dilutes their rare telling rows ($W \gtrsim 5\,k_{\text{rare}}$ on 460; $\Theta(\varepsilon^3 n)$ on 469). Orbit-local pooling avoids cross-orbit dilution.
4. On 463's Lloyd trap with an unknown body law, merged rows of $\pi_{\text{bad}}$ are information-theoretically blind to whether the split helps or hurts; one must live at least one separating split (or temporarily spend 1 extra bit).

### 1. Width Trade-Off and Belief-Derived Adaptive Width (`WeightedCeilingAudit.lean`: 1–2)
Normalize $f \ge 0$, $\sum_{i=1}^n f_i = 1$, effective width $W = 1/\|f\|_2^2 \in [1, n]$:
- **Narrow-$f$ bias (hand):** Over a family $\mathcal{F}_W$ of $M$ pre-find weightings of width $W$ (for disjoint width-$W$ bins, $M = n/W$), each weighted noise sum $\sum f_i \xi_i$ has variance $\le \sigma_{\text{find}}^2 / W$, giving $\mathbb{E}[\sup_{f \in \mathcal{F}_W} \sum f_i \xi_i] = O\big(\sigma_{\text{find}} \sqrt{\frac{\ln(2M)}{W}}\big)$ (times $\bar{h}$ in $J$): $\Theta(\sigma_{\text{find}}\sqrt{\ln n})$ at $W = 1$, $O(\sigma_{\text{find}}/\sqrt{n})$ at $W = n$.
- **Wide-$f$ dilution of rare violations (`wide_f_rare_dilution`, Lean + hand):** On a rare violating set $S_{\text{rare}}$ of size $k_{\text{rare}} = p_{\text{rare}} n$ ($\Delta_{\text{bad}} > 0$) against non-violating rows ($-\Delta_{\text{neg}} \le 0$), Cauchy-Schwarz forces $(\sum_{i \in S_{\text{rare}}} f_i)^2 \le k_{\text{rare}}/W$ (and uniform width-$W$ support puts mass $\alpha \le k_{\text{rare}}/W$). Mixing across orbits hides violations once $W \ge k_{\text{rare}}(1 + \Delta_{\text{bad}}/\Delta_{\text{neg}})$ (for uniform support; squared factor for arbitrary $\|f\|_2^2 \le 1/W$).
- **Belief-derived adaptive width (`variance_adaptive_width_scaling`, Lean + hand):** The variance-penalized dual
  $$b_{\text{var}}(Q) := \sup_{f \ge 0,\; \sum f_i = 1} \Big[\sum_{i=1}^n f_i(\hat{T}_i Q - Q_i) - c \sqrt{\sum_{i=1}^n f_i^2 \sigma_i^2}\Big]$$
  (or empirical-Bayes per-orbit shrinkage $s_o = \frac{N_o/\sigma_o^2}{\tau_0^{-2} + N_o/\sigma_o^2}$) sets $W = 1$ with **zero penalty** (`1^2·0^2 = 0`, Lean) where $\sigma_i = 0$ (no-luck exact row) and pools $W$ noisy rows to variance $\sigma^2/W$ (`W·(1/W)^2·σ^2 = σ^2/W`, Lean).
- **Two honest limits:** (a) **Convexity in $Q$** holds if $\sigma_i$ is a $Q$-independent envelope (e.g. belief find spread $\times h_i$, or frozen outer iterate); letting $\sigma_i(Q)$ vary live inside $-\sqrt{\sum f_i^2 \sigma_i(Q)^2}$ breaks convexity. (b) **Not fully hand-free:** the multiplier $c \sim \sqrt{2\ln M}$ (multiple-testing size of $\mathcal{F}_+$) or prior residual scale $\tau_0$ still must come from the family complexity / empirical Bayes; it does not vanish by itself.

### 2. No-Luck Bodies with a Belief State (`WeightedCeilingAudit.lean`: 3)
- **Random vs exact part of the landing:** With known deterministic dynamics $x_{t+1} = F(x_t, a_t)$ and unknown deterministic pay $r_\theta$, the landed **place $x_{t+1}$** is exact while the **find $r_t$** and **post-write mean $m_{t+1}$** are random (linear-Gaussian $S_{t+1}$ is deterministic). With unknown deterministic dynamics $F_\theta$, **both** $x_{t+1}$ and $m_{t+1}$ are random.
- **Late-life find variance (hand):** On one fixed noiseless linear-Gaussian body ($\tau = 0$), $S_t = 0$ after $d$ independent rows, so find variance hits **exact 0**. With observation noise $\tau > 0$ after $N_t$ rows, posterior variance drop is $\Delta v_t = O(\tau^2/N_t^2)$, giving $\operatorname{Var}(V^*(m_{t+1}) \mid b_t) \le L_V^2 \Delta v_t = O(h^2 \tau^2 / N_t^2)$ (plus $\tau^2$ on pay).
- **Does narrow $f$ ($W = 1$) become right by itself as the belief sharpens? NO, for two reasons:**
  1. **Early lucky finds persist forever (`early_lucky_find_persists`, Lean):** Even if all late rows $t \ge 1$ are exact ($\sigma_t = 0$, surprise $= 0$), an unweighted $\max_{0 \le i \le n}$ keeps row 0's lucky find $d_0 > 0$ forever ($\max(d_0, 0) = d_0$). Only variance-penalized / belief-weighted $f$ (as in $b_{\text{var}}$) downweights old uncertain rows automatically.
  2. **Recurring fresh unknowns (465):** Every newly arrived option/direction starts at prior spread $\sigma_0$, so fresh-option rows carry full $\Theta(h^2 \sigma_0^2)$ find variance forever, regardless of $n$.

### 3. Return of 460 / 469 Wrong Rests and Exact Critical Width (`WeightedCeilingAudit.lean`: 4)
Take 460's exact body ($Q_0 = 1+w$, $Q_{1a} = 1+2w$, $Q_{1b} = 0$; episode row shares $(1/2, p/2, (1-p)/2)$, horizons $(2, 1, 1)$ so $\bar{h} = 3/2$; $k_{1a} = pn/2$) under the canonical width-$W$ nonnegative family $\mathcal{F}_W = \{f \ge 0 : \sum f_i = 1, f_i \le 1/W\}$ ($W \le n/2$, $\alpha = \min(1, k_{1a}/W)$):
- **Exact phase transition at $W_c = \frac{6}{1 + 2p} k_{1a} = \frac{3p}{1 + 2p} n$ (`wrong_rest_460_critical_width`, Lean):**
  - For **$W < W_c$** ($\alpha > \frac{1+2p}{6}$): **$w^* = 0$ is the unique global minimizer** of $J_W$ over all $\mathbb{R}$ (wrong rest killed!).
  - For **$W_c < W \le n/2$** ($\alpha < \frac{1+2p}{6}$, which exists iff $p < 1/4$ — **the exact 460 threshold!**; at $p = 1/8$, $W_c = 4.8\,k_{1a} = 0.30\,n$): **$w^* = -1$ becomes the unique global minimizer** of $J_W$ over all $\mathbb{R}$, strictly beating $w = 0$ and flipping the greedy act ($Q_{1a}(-1) = -1 < 0 = Q_{1b}$, losing the **entire pay of 1**, identical to 471's lasting trap!).
  - At **$W = n$** (all rows averaged, $b = \max(0, \bar{e})$): unique global min is $w^* = -\frac{1}{1+2p} < -\frac{1}{2}$ for all $p < 1/2$ ($-4/5$ at $p = 1/8$, still full loss 1; without $\max(0,\cdot)$, exact tie $w^* = -1/2$).
- **469 (hand):** Telling rows occur with share $\varepsilon^3/16$ ($k_{\text{rare}} = \frac{\varepsilon^3}{16} n$), so cross-orbit width-$W$ pooling restores 469's wrong rest once $W = \Omega(k_{\text{rare}}) = \Theta(\varepsilon^3 n)$.
- **Structural separation:** The failure is **cross-orbit mixing**, not averaging finds. Restricting $\mathcal{F}_+$ to **orbit-local** weightings ($f_o(i) = \mathbf{1}[i \in o]/N_o$, pooling only within the same `(place, belief orbit, act)`) keeps $\alpha = 1$ on every rare telling orbit (exact on 460 and 469 for all $p > 0$) while still averaging finds within each orbit at $O(\sigma_{\text{find}}/\sqrt{N_o})$.

### 4. The Drop Question (463's Lloyd Trap): What Sees It and the Least That Must Be Lived (`WeightedCeilingAudit.lean`: 5)
Separate the two regimes cleanly:
- **Known body law ($b_{\text{pre}}$ already known):** Nothing extra needs to be lived; the trap is purely algorithmic (coordinate-wise k-means on $(\pi, a)$, escaped by joint partition+act search over $\mathcal{P}_B$).
- **Unknown body law + strict $B$-bit room (`lloyd_invisibility_from_merged_rows`, Lean):** Construct two 3-outcome, 3-act, 1-bit bodies with outcome probabilities $(0.1, 0.6, 0.3)$ and act pays $(1-\theta, 0.68, \theta)$:
  - **Body A:** $b = (0, 0.55, 1.0)$ (463's exact body).
  - **Body B:** $b = (0, 0.70, 0.70)$.
  Under $\pi_{\text{bad}} = \{\{0\}, \{1, 2\}\}$, **both Body A and Body B produce 100% identical** code-0 posterior ($0$) and code-1 posterior ($7/10$), hence **identical `(code, act, pay)` distributions across all 3 acts** (pay $0.73$). Yet switching to $\pi_{\text{alt}} = \{\{0, 1\}, \{2\}\}$ **gains $+23/500$ ($+0.046$)** in Body A ($0.776$) and **loses $-44/1000$ ($-0.044$)** in Body B ($0.686$)!
- **The least that must be lived (no score on $\pi_{\text{bad}}$'s merged rows can beat chance):**
  1. **Under a hard $B$-bit room on every episode:** Must live at least **one alternative write split** separating the merged pre-write beliefs ($Y_0 = 1$ vs $Y_0 = 2$) on some episodes — i.e., **comparing two write rules in one life** (minimum = 2 rules, or randomizing the split on a subset of episodes) is strictly necessary.
  2. **Cheaper if room may exceed $B$ temporarily:** Spend **1 extra bit** during learning to carry the pre-write distinction ($Y_0$) alongside the code until pay $r_1$ arrives (a single $(B+1)$-bit pass identifies both $b_1$ and $b_2$ and prices every $B$-bit drop offline without running two full memories in parallel), then compress back to $B$ bits.

### 5. Lean vs Hand
- **Proved in Lean (`WeightedCeilingAudit.lean`, zero sorries, standard axioms):** `wide_f_rare_dilution`, `variance_adaptive_width_scaling`, `early_lucky_find_persists`, `wrong_rest_460_critical_width`, `lloyd_invisibility_from_merged_rows`.
- **By hand:** $O(\sigma_{\text{find}}\sqrt{\ln(2M)/W})$ sample-max rate, $b_{\text{var}}$ convexity caveat and multiple-testing $c / \tau_0$, $O(h^2\tau^2/N_t^2)$ late-life find variance, 460 at $W = n$ and 469 $\Theta(\varepsilon^3 n)$ width, and orbit-local pooling separation.


---

## 45. Evaluating Splits from Lived Pre-Write Beliefs $b_{\text{pre}}$ (`77247fce`, Theory Only)

**Claim:** $W(G) := \sum_{g \in G} \max_{a \in \mathcal{A}} \sum_{i \in g} \langle b_{\text{pre}, i}, r_a \rangle$ evaluates any candidate $K$-split $G$ from lived pre-write beliefs without living $G$. *(Reconciling 478: in 478 the body law $P(\theta \mid Y_0)$ was unknown, so merged rows lacked $b_{\text{pre}}$; here $b_{\text{pre}}$ is available at each write.)*

**Guesses (stated before proof):**
1. Exact by the tower property for one terminal use (and recurring exogenous uses) when $b_{\text{pre}}$ is honest and $P(b_{\text{pre}})$ is $G$-independent; fails when next writes depend on $G$ (upstream distribution shift + coupled downstream writes) or $b_{\text{pre}}$ is miscalibrated.
2. Beliefs enter only through $|\mathcal{A}|$-dim act-pay vectors $v_i = R\,b_{\text{pre}, i}$; optimal $K$-splits dualize to $K$-subsets of acts ($\binom{|\mathcal{A}|}{K}$ running scalars, no stored $b_{\text{pre}}$'s, but lower-order $< K$ sums cannot suffice). Primal single-write moves hit a 477 cliff; dual act swaps move entire kinds at once and are monotone submodular.
3. With believed pay $\hat{r}$: honest Bayes plug-in is **exact** (no flattering) for 1 use, **underrates** untried uncertain splits for $\ge 2$ uses (value of learning missed), and **flatters** untried splits only under uncalibrated noisy $\hat{r}$ or in-sample/finite-$n$ reuse.

### 1. When $W(G)$ Is Exact and Where It Fails (`PreWriteSplitAudit.lean`: 1–2)
- **One use after the write (`one_use_split_exact_tower`, Lean):** If $b_{\text{pre}}$ is honest ($P(\theta, y) = P(y)\, b_{\text{pre}}(y, \theta)$) and $P(y)$ does not depend on $G$, then for every split $G$ and group acts $a(g)$,
  $$\sum_{g} \sum_{y \in g} \sum_\theta P(\theta, y)\, r_{a(g)}(\theta) = \sum_{g} \sum_{y \in g} P(y)\, \langle b_{\text{pre}}(y), r_{a(g)} \rangle,$$
  so maximizing $a(g)$ per group yields $W(G)$ **exactly** (on finite $n$ lived writes, $\frac{1}{n}\sum_g \max_a \sum_{i \in g}$ has $O(K/\sqrt{n})$ positive sample-max bias, vanishing as $n \to \infty$). On Body A/B this gives $.776$ and $.686$ (or $.698$ for best 2-act split on B) from rows lived under $\pi_{\text{bad}}$.
- **Use recurring after one write (hand):** Still **exact** if code $g$ is reused $m$ times with exogenous contexts $x_1..x_m$ and no belief update (replace $r_a$ by $\sum_t \mathbb{E}_{x_t} r_{x_t, a_t}$ or contingent policies $\pi(x)$); even with future observations (no later lossy writes), still exact in principle if $\mathcal{A}$ is expanded to all contingent continuation policies $\pi$ (exponentially many).
- **Next writes depending on $G$ — FAILS (`sequential_xor_lived_bpre_blind`, Lean + hand):**
  1. *Upstream distribution shift:* In 2-write XOR ($\theta, Z \in \{0,1\}$ uniform; write 1 sees $Z$, write 2 sees $\theta \oplus Z$), dropping $Z$ at write 1 collapses every lived $b_{\text{pre}, 2}$ to $1/2$, so every split $G_2$ on lived $b_{\text{pre}, 2}$ scores $1/2$ (blind to the true $1$ under $G_1^{\text{opt}}$).
  2. *Coupled downstream writes:* Scoring write 1 using fixed old downstream pay ($1/2$ for all $\theta$) scores $1/2$ for **every** split $G_1$, missing the $+1/2$ gain unlocked only by changing $(G_1, G_2)$ jointly.
  3. *Miscalibrated $b_{\text{pre}}$ (hand):* If $b_{\text{pre}}$ inherits an earlier approximate projection ($\mathbb{E}[b_{\text{pre}} \mid g] \ne P(\theta \mid g)$), exactness breaks even for one use.

### 2. Room Needed to Compare Splits and Relation to 477's Cliff (`PreWriteSplitAudit.lean`: 3–5)
Let $v_i \in \mathbb{R}^{|\mathcal{A}|}$ be $(v_i)_a := \langle b_{\text{pre}, i}, r_a \rangle$ (full $|\Theta|$-dim $b_{\text{pre}}$ is never needed; only the $(|\mathcal{A}|-1)$-dim act contrasts enter).
- **Exact Partition-to-Act-Subset Duality (`optimal_split_equals_act_subset_dual`, Lean):**
  $$\max_{|G| \le K} \sum_{g=1}^K \max_{a_g \in \mathcal{A}} \sum_{i \in g} (v_i)_{a_g} \;=\; \max_{S \subseteq \mathcal{A},\; |S| \le K} \sum_{i=1}^n \max_{a \in S} (v_i)_a.$$
  Every optimal $K$-split is pinned by its $K$-subset of acts $S$ (each write $i$ auto-assigns to $\arg\max_{a \in S} (v_i)_a$). Keeping **$\binom{|\mathcal{A}|}{K}$ running scalars** $Z(S) = \sum_i \max_{a \in S} (v_i)_a$ — **independent of $n$ and $|\Theta|$** (just **3 numbers** on 463!) — finds the **exact global optimum** in one pass with **no stored $b_{\text{pre}}$'s**!
- **Lower bound on room (`parity_lower_order_blindness`, Lean):** Lower-order sums ($|S| < K$) do **not** suffice to determine a $K$-set's score: on $\{0, 1\}^3$ ($K = M = 3$), even- vs odd-parity distributions match on all 3 singletons ($1/2$) and all 3 pairwise maxes ($3/4$), yet differ on the 3-act score ($3/4$ vs $1$). *(Scope note after Astra: since $K = M = 3$ has one full set, this rules out $< K$ order summaries, not a tight $\binom{M}{K}$ lower bound for selecting the best $K$-set out of $M > K$.)* Upper-bound room is $\min\big(\binom{|\mathcal{A}|}{K},\; |\text{kinds}|\cdot(|\mathcal{A}|-1)\big)$ (or a coreset in $\mathbb{R}^{|\mathcal{A}|-1}$ when both $|\mathcal{A}|, K$ are large).
- **Relation to 477's cliff (`bodyA_primal_cliff_vs_dual_escape`, `act_subset_submodular`, Lean):**
  - *Primal (moving writes between groups, 463's Lloyd step) has an exact 477 cliff:* On Body A with $N$ copies ($N, 6N, 3N$), moving any $k \in (0, \frac{32}{23}N]$ writes of kind $Y_0=1$ from group 1 to group 0 keeps group 0's act at $a_0$ and **strictly loses $k/10$** (even up to $\frac{32}{13}N \approx 41\%$ of the kind still loses!), while moving all $6N$ together flips group 0 to $a_m$ and gains $+\frac{23}{50}N$. Single-write price is negative; kind price is large.
  - *Dual (act-subset facility location) dissolves the cliff:* $S \mapsto \sum_i \max_{a \in S} (v_i)_a$ is **monotone submodular** (`act_subset_submodular`, Lean). Swapping **one act** automatically moves the **entire kind** of writes that prefer it (`{a_0, a_1} → {a_m, a_1}` jumps straight $.730 \to .776$!), giving Nemhauser, Wolsey & Fisher (1978, *Math. Program.*) guarantees: $1 - 1/e$ greedy, $1/2$ 1-swap, no unbounded cliff.

### 3. Believed (Unknown) Per-Setting Pay: Honest, Underrating, or Flattering? (`PreWriteSplitAudit.lean`: 6)
Three sharply different regimes:
- **(a) Honest Bayes posterior, 1 use — EXACT, NO FLATTERING (`believed_pay_honest_bayes_vs_noisy_flatter` (a), Lean):** If $\hat{r}_a = \mathbb{E}[R_a \mid \text{data}]$ is Bayes-calibrated and $R \perp \theta_i \mid H_{\text{pre}, i}$ (fresh writes), then by linearity of expectation, for **every** split $G$ — **even the winning untried $\hat{G} = \arg\max_G \widehat{W}(G)$** — the posterior-expected actual 1-use pay of running $(\hat{G}, \hat{a})$ equals $\widehat{W}(\hat{G})$ **exactly**.
- **(b) Honest Bayes posterior, $\ge 2$ uses — UNDERRATES untried uncertain splits (`(b)`, Lean):** Plugging in $\hat{r}$ drops the **value of learning $R$**: an untried act with posterior $50/50$ on $\{0, 1\}$ (mean $.5$) loses to safe $.6$ under plug-in $\widehat{W}$, even though 2-use Bayes value is $1.3 > 1.2$ — reproducing 450/465's cold-start lock when an untried act's prior mean sits below the current split.
- **(c) When it DOES flatter untried splits (`(c)`, Lean + hand):** (i) **Uncalibrated / unshrunk noisy $\hat{r}_a = r_a^* + \eta_a$:** on 2 acts with $r^* = 0$ and symmetric noise $\pm\sigma$, $\mathbb{E}[\max(\eta_1, \eta_2)] = \sigma/2 > 0$, strictly flattering noisier untried splits (optimizer's curse); (ii) **In-sample / finite-$n$ reuse (hand):** scoring splits on the same past writes that trained $\hat{r}$ couples $\hat{r}$ with realized $\theta_i$, and $\max_{G, a}$ overfits finite $b_{\text{pre}, 1..n}$.

### 4. Lean vs Hand
- **Proved in Lean (`PreWriteSplitAudit.lean`, zero sorries, standard axioms):** `one_use_split_exact_tower`, `sequential_xor_lived_bpre_blind`, `optimal_split_equals_act_subset_dual`, `act_subset_submodular`, `parity_lower_order_blindness`, `bodyA_primal_cliff_vs_dual_escape`, `believed_pay_honest_bayes_vs_noisy_flatter`.
- **By hand:** Recurring exogenous / contingent-policy extensions, miscalibrated $b_{\text{pre}}$ bias, finite-$n$ sample-max / in-sample reuse bias, Nemhauser-Wolsey-Fisher (1978) $1-1/e$ and $1/2$ bounds, and coreset room scaling.


---

## 46. Alpha-Vector Codes Over a Life and Unused Plans Read from Lived Rows (`e5e545d8`, `7fbeed17` / 483, Theory Only)

**Setup:** Each code $k \in \{1..K\}$ stands for a continuation plan $\pi_k$ with linear worth $\langle b, \alpha_k \rangle$; the write chooses $k_t = \arg\max_k \langle b_{\text{pre}, t}, \alpha_k \rangle$, acts by $k_t$, and next starts from $\text{Bayes}(\beta_{k_t}, y_{t+1})$. Building on 482 and Astra's 483, we also allow a pool $\mathcal{C}$ of $M \ge K$ candidate plans (including **unused** plans $\pi \notin S$) scored from lived rows without a model.

**Guesses (stated before proof):**
1. Own-row regression of return $G_t$ on $b_{\text{pre}, t}$ has zero normal-equation selection bias (selection is pre-outcome), and uniquely pins $\alpha_k$ everywhere iff rows sent to $k$ span $\mathbb{R}^D$ (stationary continuation); otherwise orthogonal directions are unidentified (483(b)). Counterfactual $\alpha_\pi$ for unused plans can be read from all lived rows iff outcomes reveal $\pi$'s pay AND observations are exogenous — failing under bandit feedback or closed-loop control.
2. Active-only updates reproduce 463's equation and stay trapped on 483(a), 483(b), XOR-from-safe, per-step Slot, and per-step / short-$N$ 480. Swapping in unused shadow-scored plans escapes 483(a), full-info 483(b), outcome-revealing XOR, recurrent Slot, and long-$N$ 480 — still failing under bandit feedback, closed-loop shifts, or missing candidate plans (like $k_0 = 5$ at $q = .1, N = 6$).
3. An 8-line agent runs in $O(KD + MD + KM)$ compute (or $+MD^2$ with full RLS) per step, with candidate-pool generation and closed-loop counterfactuals remaining open.

### 1. Learning $\alpha_k$ (Active) and $\alpha_\pi$ (Unused) from Lived Rows (`AlphaCodeLifeAudit.lean`: 1–2, 7)
- **Active own-row regression (`pre_selection_regression_unbiased`, Lean):** Because $k_t = \arg\max_j \langle b_t, \hat{\alpha}_j \rangle$ depends only on pre-outcome $H_t$ (never on $\varepsilon_t = G_t - \langle b_t, \alpha_k^* \rangle$), normal-equation orthogonality $\mathbb{E}[s(H_t) b_t \varepsilon_t] = 0$ holds **exactly** for any pre-outcome selection rule $s(H_t)$ whenever $b_t$ is honest, $\omega$ is Markov, and $k$'s continuation is stationary.
- **Spanning vs beliefs never sent to $k$ (`non_spanning_unidentified_extrapolation`, `wrong_way_483b_rank1_lock_vs_fullinfo`, Lean):** Because $\Delta(\Omega)$ avoids $0$, $D$ affinely independent beliefs inside cone $C_k$ already span $\mathbb{R}^D$ and uniquely identify $\alpha_k^*$ even on unseen beliefs (variance scaled by $b'^\top (B_k^\top B_k)^{-1} b'$, e.g. 463's code 1). When rank $< D$, orthogonal components $b'_\perp$ are unidentified (min-norm sets them to $0$: 463's code 0 leaves $\alpha_0(1)$ free; 483(b) locks wrong-way codes at `.4` vs `.6`). Online, moving $\beta_k$/downstream codes makes $\alpha_k^*$ non-stationary, and early bad draws can cause adaptive-stopping lock (hand).
- **Reading unused plans $\pi \in \mathcal{C}$ from lived rows (hand; corrected after Astra's red team):**
  1. **No side-memory leakage (crucial):** A shadow plan stepped from birth carries its own side memory (e.g. $Z$ in XOR), so it evaluates a **whole-episode policy from birth**, NOT switching to a code at an intermediate step $t$ (regressing its step-1 pay `1` on an active $b_{\text{pre}, 2}$ that dropped $Z$ falsely prices switching at step 1 as `1` when initializing there gets at most `c`!). To price a code entered at step $t$, the shadow continuation must initialize **freshly from $(x_t, k_t)$ available at $t$** (zero prior side memory), or else be scored/swapped only at the **earlier fork** (birth/reset). Even then, exogenous data do not guarantee spanning $b_{\text{pre}}$, and swapping a whole plan shifts all later $b_{\text{pre}}$'s.
  2. **Sufficient vs necessary counterfactual conditions (not "iff"):** Outcome-revealing pay + exogenous observations is a **sufficient** condition for pathwise counterfactual pay $G_i(\pi)$, **not necessary**: exact pathwise pay only needs to be constant on the fibres of recorded outcomes (e.g. a known sign-flipping action changes observations yet remains reconstructible), and for population means $\alpha_\pi$ Astra's channel row-span condition (NOTES_RULE after (330)) is weaker still. In particular, in deterministic XOR, observing $(Z, Y_1 = \theta \oplus Z)$ already determines $\theta = Z \oplus Y_1$ to a birth-initialized shadow carrying $Z$ even when `safe` discloses no pay! (Bandit opacity blocks XOR only when $Y_1$ is noisy or the shadow starts at step 1 without $Z$.)

### 2. Relation to 463 and Five-Body Test of Single-Code Swaps (`AlphaCodeLifeAudit.lean`: 3–7)
With $\alpha_k(\cdot) \equiv V_B(\cdot; \beta_k)$ and next write $\arg\max_j \langle \text{Bayes}(\beta_k, y), \alpha_j \rangle$, the fixed-point equation IS **463's scheme (i)** — and as 483(a) proves, updating active codes only stays trapped even at full rank. Letting codes stand for whole plans $\pi \in \mathcal{C}$ (including unused ones) and swapping one plan into the active $K$-set (482's dual) gives:

| Test body | Active-code updates only | + Unused plans $\pi \in \mathcal{C}$ read from lived rows | What still fails / must change together |
|---|---|---|---|
| **483(a)** (`.04/.06/.55/.95`, rep $2/3$) | **Fails:** rest `71/100` (`.7100`) with exact $\alpha_0, \alpha_1$ (Lean arithmetic; rank & local opt hand/483) | **Passes:** guess reveals $\theta$; 1 swap `{g0,g1}→{follow,g1}` hits `451/600` (`.7517`, `+1/24`, Lean arithmetic) | Needs `follow` in $\mathcal{C}$ (4 plans for 1 report bit). |
| **483(b)** (sure beliefs, `.4` vs `.6`) | **Fails:** rank-1 own rows lock at `.4` (Lean arithmetic) | **Passes** if outcome reveals $\theta$ (turns to `.6`, Lean arithmetic); **fails** under opaque bandit feedback | Under bandit feedback, must explore the other act on that belief. |
| **XOR** (2 writes: $Z$, then $\theta \oplus Z$) | **Fails** from safe-only (`0` gain from step 0 or step 1 alone); **passes** 1 step-0 routing swap if step 1 has `g0,g1` ($c \to \frac{1+c}{2}$, Lean; uses $K=2$ terminal acts at $c=\frac{1}{2}$, needs $K\ge 3$ at step 1 if distinct `safe` $c>\frac{1}{2}$ is kept) | **Passes at step-0 fork** for a birth-initialized shadow carrying $Z$ (deterministic $(Z, \theta\oplus Z)$ already determines $\theta$ even under `safe`!); **fails** for a step-1 code initialized without $Z$ or under noisy $Y_1$ + opaque `safe` | Step-0 fork (not step 1) must be swapped; under noisy $Y_1$ + opaque `safe`, must explore guesses and move step-0 routing + step-1 acts together. |
| **Slot life** (461: $A=\frac{1}{4}$, $M$ bits $w_B=\frac{1}{4(L+1)}$) | **Fails** per-step (any $r \le L$ steps get $r w_B < \frac{1}{4}$); 1 **shared** recurrent code **passes** once $M > 2(L+1)$ (Lean) | **Passes at episode fork** when $B_t$ is revealed: 1-bit recurrent shadow plan scores $M w_B > \frac{1}{4}$ and swaps in | Per-step codes need $\ge L+2$ steps moved together; $\mathcal{C}$ must include recurrent plans. |
| **480 sharing** ($p=0$, $N$ endings, $q$) | **Fails** per-step ($k_0$ coupled steps: $2$ at $q=.5$, $5$ at $q=.1$); 1 **shared** time-blind code ("stay on `-`, always guess `-`") gets exact $\Delta = \frac{q(N-1)}{8} - \frac{1-q}{4}(1-2^{1-N})$: optimal `49/256` at $q=.5, N=6$; **passes** for $N > 1+\frac{2(1-q)}{q}$, **fails** at $q=.1, N=6$ (Lean; with best time-indexed reader, the same 1-edit flag already gains `+.00546875` per Astra (329)) | **Passes at episode fork** since $X_t$ is always revealed: birth-initialized shadow scores recurrent/threshold plans on safe episodes | Time-blind compulsory guess loses at $q=.1, N=6$; needs time-indexed reader / threshold-$k_0$ candidate in $\mathcal{C}$. |

### 3. Eight-Line Memory Agent, Per-Step Cost, and Known Neighbours
1. **State:** active code $k_t \in \{1..K\}$ ($\log_2 K$ bits) plus $K$ code beliefs $\beta_k \in \Delta(\Omega)$ (**derived**; $K$ **chosen**).
2. **Pre-write:** exact Bayes $b_{\text{pre}, t} = \text{Bayes}(\beta_{k_{t-1}}, y_t)$ (**derived**).
3. **Write:** $k_t = \arg\max_{k \in S} \langle b_{\text{pre}, t}, \hat{\alpha}_k \rangle$ (**derived** from 482 dual).
4. **Act:** execute active code $k_t$'s act $a_{k_t}$ (**derived**).
5. **Candidate pool $\mathcal{C}$ ($M \ge K$ plans):** active $S$ plus unused shadow plans initialized strictly from the fork state available at the write being scored (no leaked side memory, **chosen** pool; discovering $\mathcal{C}$ without exponential search **unknown**).
6. **Worth update:** regress counterfactual return $G_i(\pi)$ on $b_{\text{pre}, i}$ (at the fork where $\pi$ starts) for every $\pi \in \mathcal{C}$ whose pay lies in the identifiable outcome span (**derived** within identifiable span; unidentifiable bandit/closed-loop counterfactuals **unknown**).
7. **Code swap:** on a **frozen-$\hat{\alpha}$ evaluation block** (reset after each swap or $\hat{\alpha}$ refresh — NOT an all-history sum with drifting $\hat{\alpha}$, and new post-swap neighbours start empty: Astra's $K=2$ witness $S=\{A,B\}=(0,0)$, $C=(1,0)$, $D\in\{(1,0),(0,1)\}$ matches all 5 pre-swap totals yet differs on post-swap $\{C,D\}$ `.5` vs `1`, even with constant $\alpha$!), track $K(M-K)$ running 1-swap totals $Z((S \setminus \{k\}) \cup \{\pi\})$ via top-2 active scores and swap when a neighbour beats $S$ (**derived** 482 1-swap on fixed $\hat{\alpha}$ within one block; block length / refresh schedule **chosen**; exact all-history multi-swap storage still needs $\binom{M}{K}$ or stored writes).
8. **Code meaning:** track $\beta_k = \mathbb{E}[b_{\text{pre}} \mid k]$ per active code (**derived**; cold-start exploration for unidentifiable acts **unknown**).

- **Per-step cost ($K$ codes, $M$ candidates, belief size $D$):** Compute $O(KD)$ write + $O(MD)$ shadow $\alpha$-updates ($O(MD^2)$ with full RLS, $O(D^2)$ active-only) + $O(KM)$ per-block 1-swap totals. Memory $O(MD + KD + KM)$ (or $+MD^2$ with RLS) for single-block 1-swap tracking (exact multi-swap all-history storage remains $O(\binom{M}{K})$ from 482).
- **Known neighbours (checked):** **Smallwood & Sondik (1973)** ($\alpha$-vectors, exact model-based DP); **Pineau, Gordon & Thrun (2003, IJCAI — PBVI)** (point-based $\alpha$-vectors, still model-based backups); **Hansen (1998)** & **Poupart & Boutilier (2003, NIPS — BPI)** (bounded $K$-node finite-state controllers with $\alpha_k$ and 1-node LP improvement over a **known model**). **Theirs:** $\alpha$-vector linear worths, bounded FSCs, 1-node improvement. **Ours / open:** model-free lived-row regression of $\alpha_\pi$ (including properly initialized unused shadow plans), and the two open walls (generating $\mathcal{C}$ and unidentifiable closed-loop/bandit counterfactuals).

### 4. Lean vs Hand
- **Proved in Lean (`AlphaCodeLifeAudit.lean`, zero sorries, standard axioms):** `pre_selection_regression_unbiased`, `non_spanning_unidentified_extrapolation`, `xor_one_code_escape_vs_safe_trap`, `slot_life_per_step_trap_vs_shared_escape`, `sharing_480_stationary_code_exact_gain`, plus the exact arithmetic of `later_write_483a_trap_and_unused_swap` (Bayes-optimality at $\beta_0, \beta_1$, strict write preferences, pays `71/100` and `451/600`) and `wrong_way_483b_rank1_lock_vs_fullinfo` (strict lock at `.4` given off-diagonal `0` vs `.6` given full vectors).
- **By hand:** Spanning cone variance & non-stationary $\beta_k$/adaptive-stopping caveats, rank-2 & continuous local optimality in 483(a), outcome-identification conditions (fibre-constancy / Astra's row-span vs sufficient exogenous full-info), no-side-memory fork requirement, frozen-block $O(KM)$ vs all-history $\binom{M}{K}$ 1-swap storage, and literature boundaries.


---

## 47. Growing, Refit (466), and Re-Choose (488) Under Learnt Worths (`6cc2edc9`, Theory Only)

**Setting:** Merging is dropped (490). We audit **grow (487) + refit via 466's exact push + re-choose (488)** when worths $\hat{\alpha}$ are learnt from lived rows rather than exact.

**Guesses (stated before proof):**
1. Under per-write worth error $\le e$ on **new-life** writes, greedy re-choice ($\widehat{g}_u \ge 0$) loses at most $2 e \cdot M_{\text{chg}} \le 2 T e$ (tight), and requires $e \le \widehat{g}_u / 2$ per write for strict safety; bounding error only on **old-life** writes gives no bound at all (off-support cliff).
2. The belief's uncertainty (466's push covariance) gives the **exact scale $\sigma_u$** with nothing set by hand (including catching off-support extrapolation), **NOT** a hand-free safety multiplier $z$ for high-probability monotone re-choice: risk-neutral linear Bayes wants $z = 0$ (or $z < 0$ when reversible), while unknown transitions add two belief-sized $O(\sigma_P^2)$ biases to 466's mean-body worth.
3. Without merging, the 8-line agent uses the acts $\mathcal{A}$ directly for one use, while generating multi-step candidate ways of going on (and crossing 484's hollow) remains open.

### 1. How Large May Per-Write Error Be Before Re-Choice Loses Pay? (`GrowRechooseNoiseAudit.lean`: 1–2)
By 488 (`RechooseSafe.exact_change`), $V(\text{new}) - V(\text{old}) = \sum_u q^{\text{new}}(u)\, g_u^*$ where $g_u^* = \langle b_{\text{pre}}^{\text{new}}(u),\; \alpha^{\text{old}}(\text{new}) - \alpha^{\text{old}}(\text{old}) \rangle$. Let $\varepsilon_u(c) = \langle b_{\text{pre}}^{\text{new}}(u),\; \hat{\alpha}(c) - \alpha^{\text{old}}(c) \rangle$ with $|\varepsilon_u(c)| \le e$ on changed writes $S$ (`M_chg := ∑_{u ∈ S} q^{new}(u) ≤ T`):
- **Exact per-write threshold & whole-life bound (`rechoose_error_bound_and_tightness`, Lean):**
  - Per write (corrected after Astra): exact nonloss $g_u^* \ge 0$ holds iff the **signed** error satisfies $\varepsilon_u(\text{new}) - \varepsilon_u(\text{old}) \le \widehat{g}_u$ (a large negative error helps; $|\varepsilon_{\text{new}} - \varepsilon_{\text{old}}| \le \widehat{g}_u$ and $e \le \widehat{g}_u / 2$ are worst-case sufficient tests).
  - Whole life (greedy $\widehat{g}_u \ge 0$): $V(\text{new}) - V(\text{old}) \ge -2 e\, M_{\text{chg}} \ge -2 T e$.
  - **Tightness:** On a $T$-step chain where every step pays $-(2e - \eta)$ for `new` vs $0$ for `old` with errors $(+e, -e)$, every write sees $\widehat{g}_u = \eta > 0$ and the life loses $T(2e - \eta) \to 2 T e$ (arithmetic Lean; chain realization hand). Across $R$ repeated re-choices, errors add up to $2 R T e$; in 487 (`GrowCodes`), `3Ke_tot` uses suboptimality `e_tot` in **total marginal gain**, not per-write `e`.
- **Old-life error does NOT bound new-life loss (`off_support_old_zero_error_unbounded_new_loss`, Lean arithmetic; 2-step MDP hand):** If $\hat{\alpha}$ is fitted by 466 on old-life rows $q^{\text{old}}$ only, old-life weighted error can be **exact $0$** while switching to `new` shifts step-1 traffic to an off-span belief/state $S_{\text{un}}$ with arbitrary extrapolation error $L > 0$, losing $L$. Thus the error bound **must** hold on `new`-life writes $q^{\text{new}}$, not `old`-life writes!

### 2. Does Belief Uncertainty Give the Margin Without Hand Constants? (`GrowRechooseNoiseAudit.lean`: 3–6)
**Split answer — YES for the scale $\sigma_u$ (from joint covariance, linear regime), NO for a monotone safety multiplier $z$:**
1. **What 466's belief DOES and DOES NOT give (corrected after Astra):** 466's exact push gives a **first-order (tangent)** covariance $\Sigma_\alpha \approx (v^\top \Psi v)(I - P)^{-1} C (I - P)^{-\top}$ of the mean-body worth (exact only for known transitions and linear pays; $O(\sigma_P^2)$ approximate when $P$ is unknown). Computing the contrast scale $\sigma_u := \sqrt{b_u^\top \Sigma_{\Delta\alpha}\, b_u}$ requires the **joint** covariance across codes (including cross-covariance $\operatorname{Cov}(\alpha_{\text{new}}, \alpha_{\text{old}})$ — per-code marginals alone cannot tell identical `Var=0` from opposite `Var=4`!). That scale shrinks on **in-span** feature directions and stays large on **off-span** directions (note: unvisited beliefs can be low-variance if features span them, while visited collinear rows remain uncertain).
2. **Expected-pay honesty vs two biases (`mean_body_worth_466_switches_wrongly`, `new_traffic_covariance_flips_expected_gain`, Lean):**
   - Under **known augmented (state + observation) transitions AND pay-independent routing** (worth linear in unknown pays $r$): 466 equals the exact posterior mean worth, so **margin $= 0$** already gives $\mathbb{E}_{\text{post}}[V(\text{new}) - V(\text{old})] \ge 0$ (no hand margin for expected gain; individual lives can still lose arbitrarily often on skewed laws, e.g. `-1` w.p. `.99`, `+100` w.p. `.01`!).
   - Otherwise, **two** biases appear: (i) nonlinearity $(I - \bar{P})^{-1}\bar{r} \ne \mathbb{E}[(I - P)^{-1}r]$ — 1-state loop $P \in \{0, 4/5\}$, $r = 1$ vs sure $2$ gives mean-body $5/3 < 2$ vs true posterior mean $3$, **losing $1$** (Lean; finite $T \ge 3$ hand); (ii) $\operatorname{Cov}(q_u^{\text{new}}, D_u) \ne 0$ (which can also arise via **observations of unknown rewards** steering later beliefs/routing even with known physical transitions!) — 2-world witness has $\mathbb{E}[D] = +1/2 > 0$ yet $\mathbb{E}[q^{\text{new}} D] = -1/2 < 0$ (Lean; absorbed only if the belief carries the joint posterior $P(\theta \mid u, \text{new})$).
3. **Why NO positive safety multiplier $z$ follows from the belief alone (`cantelli_margin_scale_vs_multiplier`, `reversible_vs_irreversible_bayes_margin`, Lean):**
   - By Cantelli's bound (Lean — requires the **actual** posterior mean $\mu > 0$ and **actual** contrast variance $\sigma^2$, not 466's tangent plug-in!), $\mu \ge z\,\sigma$ caps single-write loss probability at $P(X \le 0) \le \frac{1}{1 + z^2}$. Even where the belief gives exact $(\mu, \sigma)$, the dimensionless **$z$** still comes from an external risk tolerance $\delta$!
   - Under risk-neutral Bayes, the threshold is **$0$** for a free 1-shot switch, **$c_{\text{sw}}/H$** for an irreversible switch with refit cost $c_{\text{sw}}$, and **strictly negative** ($-\delta_0 < 0$ for $\delta_0 < \sigma/3$, Lean) when switching is reversible and reveals the new code's worth!

### 3. Eight-Line Memory Agent Without Merging (Grow + Refit + Re-Choose)
1. **State:** active code $k_t \in S$ ($|S| \le K'$, e.g. $K' = 3K$ per 487), carrying place/time-conditioned meanings $\beta_k(x, t)$, worths $\hat{\alpha}_k$, and joint covariance $\Sigma_\alpha$ (**derived** structure; $K'$ **chosen**).
2. **Pre-write:** exact Bayes $b_{\text{pre}, t} = \text{Bayes}(\beta_{k_{t-1}}(x_{t-1}, t-1), y_t)$ (**derived**).
3. **Write (re-choose):** between fixed before/after controllers (488), $k_t = \arg\max_{k \in S} \langle b_{\text{pre}, t}, \hat{\alpha}_k \rangle$ (optional safety gate $\widehat{g}_u \ge z\,\sigma_u$: tangent $\sigma_u$ from joint 466 covariance; $z$ **chosen** from risk tolerance $\delta$, or $0$ for linear expected pay).
4. **Act:** execute code $k_t$'s act $a_{k_t}$ (**derived**).
5. **Candidate ways of going on $\mathcal{C}$:** for **one use after the write**, $\mathcal{C} = \mathcal{A}$ (the acts themselves — **derived**, no hand list); for a **multi-step life**, where $\mathcal{C}$ comes from without searching over plans or planning through a model (and how to cross 484's hollow) is **unknown**.
6. **Refit worths (466):** during a **fixed-continuation** block, run 466's exact push ($O(d^2)$ per code) to update $\hat{\alpha}_k$ and joint $\Sigma_\alpha$; after any write-rule change, old targets shift (469), so 466 must reset/re-accumulate on the new fixed continuation (**derived** fixed linear policy; nonlinear/unknown-$P$ bias, post-change refit delay, and non-spanning directions **unknown**).
7. **Grow codes (487):** over a **fixed-$S$, fixed-$\hat{\alpha}$ evaluation stream** (reset after each growth/re-choice, or else storing tags), tally candidate marginal gains $\sum_i \max(0, \langle b_{\text{pre}, i}, \hat{\alpha}_c \rangle - \max_{k \in S} \langle b_{\text{pre}, i}, \hat{\alpha}_k \rangle)$ and add the best $c \in \mathcal{C}$ up to $K'$ codes (**derived** 487 for one write with known $\hat{\alpha}_c$; reading $\hat{\alpha}_c$ outside 485's outcome span **unknown**; block cadence **chosen**).
8. **Code meaning:** track $\beta_k(x, t) = \mathbb{E}[b_{\text{pre}} \mid k, x, t]$ per active code, refitting worths and meanings after each controller switch per 488 (**derived**).

- **Per-step cost ($K'$ codes, $M = |\mathcal{C}|$ candidates, dim $d$, within a fixed-controller block):** $O(K' d)$ write + $O(d^2)$ active-code 466 push + $O(M d)$ streaming marginal tally (requires fixed $S, \hat{\alpha}$ over the block, else extra tag memory); memory $O((K' d)^2)$ for joint contrast covariance (or $O(K' d^2)$ without cross-code contrast variance).

### 4. Lean vs Hand
- **Proved in Lean (`GrowRechooseNoiseAudit.lean`, zero sorries, standard axioms):** `rechoose_error_bound_and_tightness` (per-write/whole-life bounds + tightness arithmetic), `off_support_old_zero_error_unbounded_new_loss` (2-state weighted arithmetic), `mean_body_worth_466_switches_wrongly`, `new_traffic_covariance_flips_expected_gain`, `cantelli_margin_scale_vs_multiplier` (exact-mean/exact-variance distribution-free Cantelli), `reversible_vs_irreversible_bayes_margin`.
- **By hand:** $T$-step chain and 2-step MDP realizations of Theorems 1–2, signed per-write iff condition, $2RTe$ multi-rechoice & 487 total-gain `3Ke_tot`, joint cross-code 466 covariance & in-span vs off-span precision, finite-$T$ ($T \ge 3$) nonlinearity, augmented-transition / pay-independent-routing condition, fixed-block streaming cost, and 469 post-change refit reset.


---

## 48. Lean Formalization of 495 and the Sharing Side of $\mathbb{E}[V^*_0 - H_0]$ (`d8adf340`, Theory Only)

**Setting:** Formalize 495's three-part split in Lean, and determine via 485's row-span test when sharing across things (479, 465) makes $H_0$ rise for **ways never lived** by ordinary fit on lived rows alone, and when it must stay silent.

**Guesses (stated before proof):**
1. 495's telescoping identity and Jensen nonnegativity for $H(b) = \max_k \langle b, \alpha_k \rangle$ hold identically for any finite horizon and honest merged belief.
2. Sharing makes $H_0$ rise for a never-lived way $\pi$ from lived rows alone **iff** restricting the channel $L$ to the belief's allowed sharing-law family $\mathcal{P}$ places $F_\pi$ inside $\operatorname{rowspan}(L_{\mathcal{P}})$: hard sharing ($q = 1$) or exchangeable 479 sharing with $\ge 2$ lived doors passes, while unknown $q$ with 1 lived door, unverified membership of the unlived door in the shared kind, and 465's safe-only cold start all lie outside the row span and must stay silent.

### 1. Item 495 in Lean (`Split495AndSharingAudit.lean`: 1–2)
- **Exact 3-part telescoping (`split_495_telescoping`, Lean):** For any horizon $m$ with $H_{\text{pre}}(m) = 0$,
  $$V^*_0 - \sum_{t<m} R_t = (V^*_0 - H_{\text{pre}}(0)) + \sum_{t<m}(H_{\text{pre}}(t) - H_{\text{post}}(t)) + \sum_{t<m}(H_{\text{post}}(t) - R_t - H_{\text{pre}}(t+1)),$$
  and term 3 is $\ge 0$ whenever $H_{\text{post}}(t) \ge R_t + H_{\text{pre}}(t+1)$ for all $t < m$.
- **Drop term $\ge 0$ by Jensen (`max_linear_jensen_nonneg`, Lean):** For $H(b) = \max_{k \in \text{Fin } K} \langle b, \alpha_k \rangle$ ($K > 0$) and any group $I_g$ with masses $p_i \ge 0$ and honest merged belief $P_g \beta_g = \sum_{i \in I_g} p_i b_i$, $P_g H(\beta_g) \le \sum_{i \in I_g} p_i H(b_i)$, so $\mathbb{E}[H_t(\text{before}) - H_t(\text{after})] \ge 0$ always.

### 2. Sharing and 485's Restricted Row-Span Test (`Split495AndSharingAudit.lean`: 3–5)
Let $\mathcal{P}$ be the family of body laws (sharing hypotheses + parameters) allowed by the belief, $L_{\mathcal{P}}(y, \lambda) = P_\lambda(Y = y)$ the channel to **lived records $y$**, and $F_\pi(\lambda) = \mathbb{E}_\lambda[\text{pay of unlived way }\pi]$.
- **Criterion (`row_span_485_sound_and_silent`, Lean — sufficiency and two-law obstruction; full converse existence by hand / 485):** Ordinary linear fit $\sum_y c(y)(Lp)(y)$ on lived records identifies $F_\pi \cdot p$ for every prior $p$ on $\mathcal{P}$ when $F_\pi \in \operatorname{rowspan}(L_{\mathcal{P}})$; conversely, whenever two laws $p_1, p_2$ on $\mathcal{P}$ satisfy $Lp_1 = Lp_2$ and $F_\pi \cdot p_1 \ne F_\pi \cdot p_2$, no lived-row score exists — the fit **must stay silent** (any rise in $H_0$ then comes strictly from the prior over $\ker(L_{\mathcal{P}})$, not lived rows).
- **What sharing does:** Sharing shrinks $\mathcal{P}$ (deleting independent columns from $L$), shrinking $\ker(L_{\mathcal{P}})$ until $F_\pi \in \operatorname{rowspan}(L_{\mathcal{P}})$. Same for linear features: $\phi_{\text{unlived}} \in \operatorname{span}\{\phi_{\text{lived}}\}$ passes, while any orthogonal component $\phi_\perp$ stays silent (hand).

**Exact small-sum boundary (479 & 465; safe pay $3/4$, unlived door/option; corrected after Astra):**

| Case & allowed law family $\mathcal{P}$ | Lived records | Unlived way $\pi$ | 485 test & exact small sum | $H_0$ from lived rows |
|---|---|---|---|---|
| **1. Hard sharing** ($q = 1$, 2 doors, $\theta_1 = \theta_2$) | Door 1 ($y_1$) | Door 2 ($\theta_2$) | $L|_{\{(0,0),(1,1)\}} = I_2$; $c(y_1) = y_1$ fits $(0, 1)$ (Lean) | **Rises exactly** (`0` or `1`) |
| **2. Unknown $q \in [0,1]$, 1 lived door** ($\mu = \frac{1}{2}$) | Door 1 ($y_1$) | Guess Door 2 $= y_1$ | `shared` & `indep` both give $Lp = (\frac{1}{2}, \frac{1}{2})$, pays `1` vs `1/2` (Lean) | **Must stay silent** (no $c$ exists) |
| **3. Any exchangeable binary triple** (incl. 479 unknown $(q, \mu)$), 2 lived doors, unlived Door 3 | Doors 1, 2 $(y_1, y_2)$ | Fixed contingent plan $\pi_3$: match if $y_1=y_2$, else safe $\frac{3}{4}$ | **$c(\text{match}) = 1$, $c(\text{mismatch}) = \frac{1}{4}$** matches unconditional $\mathbb{E}[\pi_3]$ for **EVERY exchangeable binary triple** ($S \in \{0,3\}$: `1`; $S \in \{1,2\}$: match w.p. $1/3$ pays `0`, safe w.p. $2/3$ pays $3/4$, mean $\frac{1}{2} = \frac{1 + 2\cdot\frac{1}{4}}{3}$)! At $(q, \frac{1}{2})$: $\frac{5+3q}{8} > \frac{3}{4} \iff q > \frac{1}{3}$ (`13/16` at $q=\frac{1}{2}$, Lean). *(Crucial scope after Astra: $c(y_1, y_2)$ prices the **unconditional** expectation of fixed $\pi_3$, NOT conditional value given $(y_1, y_2)$ — at $q=0,\mu=\frac{1}{2}$, match scores `1` vs conditional `.5`, mismatch scores `.25` vs `.75`!)* | **Rises for fixed contingent $\pi_3$** from lived rows alone |
| **4. Unverified Door-3 membership** (`all 3 shared` vs `only 1&2 shared, 3 indep fair`) | Doors 1, 2 $(y_1, y_2)$ | $\pi_3$ on Door 3 | Both give identical $Lp = (\frac{1}{2}, \frac{1}{2}, 0)$; under `only 1&2 shared`, $y_1 = y_2$ always so $\pi_3$ always guesses and pays **`1/2`** (not `5/8`!) vs `1` (Lean) | **Must stay silent** (membership is a prior premise!) |
| **5. 465 cold start** (safe-only lived) | Safe only (`1` always) | Fresh option from unknown $\nu$ | $Lp = (1)$ for every $\nu$; cannot separate $\mu_1 \ne \mu_2$ (Lean). Once $\ge 1$ exchangeable option is lived, lived pays identify $\mathbb{E}_\nu[\text{opt}]$ and raise $H_0$ (hand). | **Silent** at safe-only; **rises** once $\ge 1$ option lived |

**Takeaway (tightened after Astra):** Sharing lets ordinary lived-row fits raise $H_0$ for a **never-lived** fixed contingent way $\pi$ **only when** (i) the **prior** commits $\pi$ to a shared/exchangeable law linking it to lived members (Case 3 vs Case 4), AND (ii) lived records identify the **target functional $F_\pi$** (not necessarily all sharing parameters: Case 3 identifies $F_{\pi_3}$ under arbitrary exchangeability even when higher dependence is unidentified!).

### 3. Lean vs Hand
- **Proved in Lean (`Split495AndSharingAudit.lean`, zero sorries, standard axioms):** `split_495_telescoping`, `max_linear_jensen_nonneg`, `row_span_485_sound_and_silent` (sufficiency + two-law obstruction), `sharing_479_one_vs_two_lived_doors` (including arbitrary exchangeable binary triple & $(q, \mu)$ specialization), `unverified_membership_and_cold_start_silence` (`1` vs `1/2`).
- **By hand:** Converse existence of a two-law obstruction when $F_\pi \notin \operatorname{rowspan}(L_{\mathcal{P}})$ (485), conditional-vs-unconditional bias warning for $c(y_1, y_2)$, linear-feature span $\phi_{\text{unlived}} \in \operatorname{span}\{\phi_{\text{lived}}\}$ vs $\phi_\perp$, prior-only rise over $\ker(L_{\mathcal{P}})$, and 465 post-trigger cascade.


---

## 49. One Agent for One Fully Seen Continuous Body (`322e1f55`, Theory Only)

**Setting:** One body for the whole life, unknown motion and pay, continuous places $s \in \mathbb{R}^{d_s}$, own lived rows only, exact Bayes on the features in use, no rollouts/draws/probes/plans.

**Guesses (before Astra's attack):** Even when 495 terms 2 and 3 read `0`, the agent will still stay at a loss on a small exact life whenever (a) a better act/region lies outside the lived feature span (485/499 cold start — sits in 495 term 1), (b) 494's mean-body nonlinearity or traffic-gain covariance steers a re-choice wrongly under unknown transitions, or (c) feature error $\varepsilon > 0$ amplifies as $O(m^2\varepsilon)$ under 476 (475).

### 1. Are Memory Codes Needed in a Fully Seen Body?
- **For physical state:** **No** (**derived** — $s_t$ is already Markov given the unknown body law $\theta$).
- **For the belief about $\theta$:** **Not needed when room holds exact $O(d^2)$ Bayes** on $d$ features (**derived**: compressing exact sufficient statistics $(A_t, b_r, B_s)$ into $K$ discrete codes only adds nonnegative drop loss, 495 term 2).
- **Where codes still enter:** ONLY (i) if memory is capped below $O(d^2)$ (nonlinear/slot belief compression — **chosen** cap, priced by 495 term 2), or (ii) as a $K$-piece max envelope $H(s) = \max_{k \in S} Q_k(s)$ grown by 487/488 to expand a limited linear critic/actor class (**chosen** $K$; 495 drop term stays `0` if $b_t$ is uncompressed).

### 2. The Agent Specification (Every Piece Marked)
- **Feature map & prior:** $\phi(s, a) \in \mathbb{R}^d$ (**chosen**: continuous states need a basis for linear exact Bayes); Gaussian prior $(A_0, \theta_{r,0}, \Theta_{s,0}, \sigma_r^2, \Sigma_s)$ (**chosen**: required for Bayes on one body with no cross-body sharing, 499).
- **State carried:**
  1. Exact policy-invariant body sufficient statistics $(A_t = A_0 + \sum_{i \le t}\phi_i\phi_i^\top,\; b_{r,t} = \sum \phi_i r_i,\; B_{s,t} = \sum \phi_i s'_{i}{}^\top)$ (**derived**: exact Bayes given $\phi$ and Gaussian model; policy-invariant by 340).
  2. Current controller $(Q_w(s, a) = \phi(s, a)^\top w,\; \pi)$ — or $K'$-piece bank $\{(w_k, \pi_k)\}_{k \in S}$ if expanding linear $Q$ (**chosen** $K' = 1$ default; $K' > 1$ **chosen** only for multi-mode capacity).
  3. Bounded lived-row store $\mathcal{B}$ of size $N_{\text{buf}}$ holding $(s_i, a_i, r_i, s'_i, h_i)$ (**chosen** $N_{\text{buf}}$: required by **469** because targets $\phi(s'_i, \pi(s'_i))$ on old rows shift whenever $\pi$ moves, so no fixed $O(d^2)$ matrix stays exact across actor changes; horizon $h_i$ **chosen** from episode length/rig, since average-pay contraction $\lambda > 0$ is **unknown** on continuous bodies, 474).
  4. **495 ledger** (taking yardstick $H_t(s_t, b_t) := Q_w(s_t, \pi(s_t))$, terminal $H_m = 0$): Term 2 $= 0$ (**derived**: exact Bayes kept AND state-only $H_t$ ignores $b_t$, pushing all value-of-learning into Term 1!); Term 3 $= \sum_{t=0}^{m-1} (H_t - r_t - H_{t+1})$ (**derived** episodic accounting identity on lived rows; single-life finite-sample variance **unknown**).
- **One objective (476, descending in $w$, ascending in $\pi$):**
  $$J(w, \pi) = \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} Q_w(s_i, a_i) + \frac{1}{|\mathcal{B}|}\sum_{i \in \mathcal{B}} Q_w(s_i, \pi(s_i)) + 2\bar{h}\max_{i \in \mathcal{B}}\!\big(\hat{r}_i + Q_w(\hat{s}'_i, \pi(\hat{s}'_i)) - Q_w(s_i, a_i)\big)$$
  - **Scope marks:** **Derived** (no false joint rest, 476) ONLY for exact conditional means, covered rows, realizable linear $Q_w$, and unrestricted/tabular $\pi$ (at exact realizability for fixed $\pi$, $\min_w J(w, \pi)$ matches 466's exact no-rate fixed-policy worth $w(\pi) = (I - \hat{P}_\pi)^{-1}\hat{r}_\pi$). Using $(\hat{r}_i, \hat{s}'_i)$ from the mean body (466 principle: worth read from body belief; exact for deterministic interpolated body, **chosen** mean-body plug-in when stochastic/uncertain, incurring 494 bias!), applying $J$ to finite $\mathcal{B}$ and continuous parametric $\pi$, and $O(m^2\varepsilon)$ long-life loss (475) are **chosen / unknown**.
- **Per-row update (on each lived row $(s_t, a_t, r_t, s'_{t})$):**
  1. **Body Bayes (exact):** rank-1 Sherman-Morrison update of $(A_t, b_{r,t}, B_{s,t})$ and posterior mean $(\hat{\theta}_r, \hat{\Theta}_s)$ (**derived**, no rate, given $\phi$ and Gaussian prior).
  2. **Append row to $\mathcal{B}$** (**chosen** FIFO/window $N_{\text{buf}}$ to handle 469 without $O(t)$ growth).
  3. **Fixed-controller refit (476 / 466 / 488):** hold $\pi$ fixed across a block of $B_{\text{blk}}$ rows (**chosen** cadence per 488 refit-before-switch) and solve the convex LP $\min_w J(w, \pi)$ on $\mathcal{B}$ (**derived** exact convex solve for fixed $\pi$, no rate; agrees with 466's $O(d^2)$ push when $\varepsilon = 0$ on a fixed policy, differs when $\varepsilon > 0$).
  4. **Controller update (476 / 488, margin $0$):** update $\pi$ to maximize $J(w, \pi)$ on $\mathcal{B}$ (finite acts: exact $\arg\max_a Q_w(s, a)$ has no rate; continuous $a$: requires **chosen** optimizer/step-size or concave-in-$a$ $Q_w$; switch margin $= 0$ per 494). Optional code growth (487): only if $K' > 1$ (**derived** for one-use acts $\mathcal{A}$; multi-step candidate generation **unknown**).
  5. **Act:** play $a_t = \pi(s_t)$ (**chosen** greedy execution with no bonus/noise/worth-of-information; leaves 495 Term 1 open).

### 3. Settled / Explicitly Open (Not Patched)
- **469 (shifting targets):** Handled by **chosen** buffer $\mathcal{B}$ (re-evaluating $\mathcal{B}$ on switch); fixed-$O(d^2)$ exact tracking across arbitrary $\pi$ changes is impossible (469).
- **494 (mean-body vs mean-worth & traffic-gain covariance):** **Unresolved / unknown** without rollouts or draws! Mean-body $(\hat{r}_i, \hat{s}'_i)$ is **chosen** (exact only for known augmented transitions + linear pays + pay-independent routing); off-support new-life error and skewed-life losses at margin `0` remain open.
- **495 Term 1 ($\mathbb{E}[V^*_0 - H_0]$, ways not known):** **Open / unknown**, NOT patched. On one body (499), acts/places outside the lived feature span stay silent (485) and state-only $H_t$ ignores belief value — cold-start locks remain unsolved here.

### 4. Cost per Row ($d$ features, buffer $N_{\text{buf}}$, $K'$ codes)
- **Ordinary row (within fixed-$\pi$ block):** $O(d^2)$ exact Bayes body update + $O(K' d)$ act/write (**$O(d^2 + K' d)$** compute, **$O(d^2 + N_{\text{buf}} d)$** memory, independent of life length $t$).
- **Controller-switch row (every $B_{\text{blk}}$ rows):** solving $\min_w J(w, \pi)$ and updating $\pi$ on $\mathcal{B}$ costs $O(\text{LP}(N_{\text{buf}}, d))$ (or $O(N_{\text{buf}} d)$ per subgradient step; **chosen** $N_{\text{buf}}, B_{\text{blk}}$).


---

## 50. Deriving the Recurring Belief Input from Exact Bayes — and Its Exact Connected-Life Limit (`3625a9ee`, Theory Only)

**Question:** Put the belief back into the worth fitted on own lived rows. Derive from exact Bayes (what the next row changes, and what that changes for the acts) the recurring belief input — with no hand-picked summary — state when it is enough (468), give the smallest connected life where it is not (467's hub & 3-place corridor), or say cleanly where it cannot be derived.

**Guesses (stated before proof):**
1. From exact $D$-dimensional linear-Gaussian Bayes $(m, S)$, one lived row shifts $(m, S)$ along a single rank-1 vector $g_t = S\phi_t/\sqrt{\phi_t^\top S\phi_t + \tau^2}$; projecting onto the open acts at place $x$ yields the uniquely derived minimal local sufficient statistic $(\mu(x), \Sigma(x))$ (`μ_a = φ_aᵀ m`, `Σ_ab = φ_aᵀ S φ_b`), closed under exact Bayes updates at $x$ and invariant to $D$ and $O(d)$ rotations.
2. It is **exact** whenever all future-relevant features lie in the local act span (465 decoupled options, single-place correlated bandits, 468 on self-returning components), **breaks** without place $x$ on 467's 2-place hub vs dead-end, and **breaks even WITH place $x$ (468)** on the 3-place corridor chain $x_0 \to x_1 \to x_2$.
3. Therefore, a summary that is simultaneously **universally sufficient on connected bodies** AND **recurring in one life** **cannot be derived** from exact Bayes alone: connected corridors force carrying all future reachable features (destroying one-life recurrence unless the body itself is locally modular).

### 1. Exact Derivation from Linear-Gaussian Bayes (`LocalBeliefSummaryAudit.lean`: 1–2)
Let the body have linear-Gaussian pay $y = \phi(x, a)^\top \theta + \varepsilon$ (independent errors, known $\tau^2$) and belief $\theta \sim \mathcal{N}(m, S)$ on $\mathbb{R}^D$ (for linear-Gaussian motion+pay $(r, s') = \Theta^\top \phi(x, a) + \varepsilon$, sharing one input covariance $S$ requires matched matrix-normal noise/prior scaling; unknown $\tau^2$ also requires sample count and prior alongside residual sum of squares):
- **What one lived row $(x, a_0)$ changes:** Innovation variance $v = \phi_{a_0}^\top S \phi_{a_0} + \tau^2$, rank-1 direction $g = S \phi_{a_0} / \sqrt{v}$, exact update $m' = m + \frac{S\phi_{a_0}}{v}(y - \phi_{a_0}^\top m)$ and $S' = S - \frac{(S\phi_{a_0})(S\phi_{a_0})^\top}{v}$.
- **What that changes for the acts at place $x$ (`bayes_update_rank1_direction_and_act_closure`, Lean):** Define local act-belief $\mu_a(x) := \phi_a^\top m$ and $\Sigma_{ab}(x) := \phi_a^\top S \phi_b$. Under exact $D$-dim Bayes:
  $$\mu'_b(x) = \mu_b(x) + \frac{\Sigma_{b, a_0}(x)}{\Sigma_{a_0, a_0}(x) + \tau^2}\big(y - \mu_{a_0}(x)\big), \qquad \Sigma'_{bc}(x) = \Sigma_{bc}(x) - \frac{\Sigma_{b, a_0}(x)\,\Sigma_{c, a_0}(x)}{\Sigma_{a_0, a_0}(x) + \tau^2}.$$
  **Zero dependence on $D$, nothing hand-picked!** At fixed $x$, $(\mu(x), \Sigma(x))$ (plus $\tau^2$) is **strictly closed** under exact Bayes at $x$ and minimal for all **one- and two-report predictive laws** there (not necessarily minimal for worth itself: at $h = 1$, worth needs $\mu(x)$ only!). It captures cross-act correlations (467(b)), is $O(D)$-invariant (473), and spans at most $\min(p, D)$ even for arbitrarily nonlinear continuous acts at finite $D$. When arriving at $x'$ from a prior place $x$, the full belief $S$ computes the arrived $(\mu'(x'), \Sigma'(x'))$, which the worth reads (468).
- **When it is enough (`local_belief_sufficient_when_future_in_span`, Lean; tightened after Astra):** Exact for a single-place correlated bandit or decoupled cluster whose future features stay in $\operatorname{span}\{\phi(x, a)\}$ at every subsequent place (a current full span at $x$ alone does not validate local-only reads at later places). For 465's distinct independent later options (which lie *outside* today's span!), local sufficiency holds by subtracting an action-independent tail when timing/arrival is independent (or under a known law for fresh items); and recurrence alone does not identify a worth without trying acts (465 cold start).

### 2. Smallest Connected Lives Where It Fails — and Why No Universal Local Summary Exists (`LocalBeliefSummaryAudit.lean`: 3–5)
1. **Placeless $W(\mu, \Sigma, h)$ fails on 467's 2-place hub vs dead-end (`hub_vs_deadend_467_breaks_placeless_summary`, Lean):** Hub $H$ (stays at $H$ for $h = 3$ steps) vs dead-end $D$ (moves to $0$-pay sink $Z$ after step 1), $\theta \in \{-1, +1\}$ fair, safe $= 0$: local $(\mu, \Sigma, h)$ is **identical** at $H$ and $D$, yet $V^*(H) = 1 \ne 0 = V^*(D)$ (same break for Gaussian $\theta \sim \mathcal{N}(0, \sigma^2)$: $2\sigma/\sqrt{2\pi}$ vs $0$, hand). **468's `(x', μ(x'), Σ(x'), h')`** separates $H \to H$ from $D \to Z$, **but** indexing by place $x'$ breaks sharing across distinct places (a unique hub whose $\sigma$ only shrinks once cannot be learnt from other places in one life).
2. **Even 468's `(x', μ(x'), Σ(x'), h')` fails on the 3-place corridor chain (`corridor_chain_breaks_place_plus_local_belief_468`, Lean):** Deterministic chain $x_0 \to x_1 \to x_2$ ($h = 3$, $\theta \in \{-1, +1\}$ fair): at $x_0$, `probe` pays $-\frac{1}{10} + \frac{\theta}{100}$ (mean $-\frac{1}{10}$, reveals $\theta$ from pay alone!) and moves to $x_1$, while `skip` pays $0$ and moves to $x_1$; at $x_1$, the sole act `walk` has feature $\phi = 0$ (pays $0$) and moves to $x_2$; at $x_2$, `use` pays $\theta$ and `safe` pays $0$.
   - At $x_1$, local $(\mu(x_1), \Sigma(x_1)) = (0, 0)$ is **100% identical** after `probe` and `skip`, while pre-disclosure expected worths at $x_1$ differ ($V^*(x_1, \text{known}) = \frac{1}{2} \ne 0 = V^*(x_1, \text{unk})$).
   - Thus for **every** worth function $W$ of `(x_1, μ(x_1), Σ(x_1), h)`, `probe` gets $-\frac{1}{10} + W < 0 + W$ (`skip`), losing $\frac{2}{5}$ (for Gaussian $\theta$ with noiseless disclosure, loss is $(\sigma/\sqrt{2\pi} - \frac{1}{10})_+$, hand).
3. **No fixed-radius local summary suffices (`k_step_corridor_forces_full_future_span`, Lean arithmetic + hand):** Extending the input to any $(k-1)$-step neighborhood around $x_1$ fails identically on a $k$-step zero-feature corridor. *(Note after Astra: worth can ignore even reachable features such as a forced linear terminal pay needing no covariance; conversely, Astra's stronger worst case — a zero-feature hub where choosing $\pm u$ observes $Y = u^\top \theta + \mathcal{N}(0, 1)$ then chooses $u^\top\theta$ or safe $0$, giving $Q(u) - Q(-u) = 3 u^\top m$ and residual strictly increasing in $u^\top S u$ — forces recovering the **entire** $(m, S)$ from act-worth values $Q(e_i), Q(e_i + e_j)$!)*

**Plain verdict:** Exact Bayes uniquely derives $(\mu(x), \Sigma(x))$ as the **local** predictive sufficient statistic (exact on decoupled/local-span bodies and learnable when local unknowns recur and are tried, 465/468). A compressed summary that is **both** exact on arbitrary connected lives **and** recurring in one life **cannot be derived** — one-life learning of the worth of belief relies on the body having local/modular recurring structure (not a missing algebraic formula).

### 3. Lean vs Hand
- **Proved in Lean (`LocalBeliefSummaryAudit.lean`, zero sorries, standard axioms):** `bayes_update_rank1_direction_and_act_closure`, `local_belief_sufficient_when_future_in_span`, `hub_vs_deadend_467_breaks_placeless_summary`, `corridor_chain_breaks_place_plus_local_belief_468`, and the corridor arithmetic `k_step_corridor_forces_full_future_span` (`-(1/10) + W_rad < 0 + W_rad`).
- **By hand:** Motion+pay matrix-normal scaling & unknown-$\tau^2$ caveats, predictive vs worth minimality, 465 independent-tail factoring & cold-start caveat, Gaussian noiseless-disclosure counterparts, Astra's full-$(m,S)$-forcing zero-feature hub, and the sufficiency-vs-recurrence trade-off.


---

## 51. Adding 1-Step Return Shifts $\gamma_a$ to Return Beliefs: Closure, 2-Row Delay Break, and No Finite End (`6482e158`, Theory Only)

**Input:** Known-way return means $\mu_c = \psi_c^\top m$, joint spread $\Sigma_{cc'} = \psi_c^\top S \psi_{c'}$ (466 push, assuming known transitions $P_c$ so returns are linear in $\theta$), plus for each act $a$ the 1-step rank-1 return shift $\gamma_{a, c} = (\psi_c^\top S \phi_a) / \sqrt{\phi_a^\top S \phi_a + \tau^2}$ (where $g_a = S\phi_a / \sqrt{v_a}$ is pushed through 466 onto the arrived return vectors $\psi_c$). Used strictly as an input to a worth fitted on lived pay.

**Guesses (stated before proof):**
1. $(\mu, \Sigma, \{\gamma_a\})$ is **exact** for 1-learning-step lives (act once, then commit to one of the known ways — passing Lead's timing break, 467's hub, §50's corridor, and Astra's compulsory hub), **NOT closed under exact Bayes** even for one act repeated twice (because $\gamma$ collapses alignment and nuisance variance into one ratio), and closed only when every observation feature $\phi_a$ lies in $\operatorname{span}\{\psi_c\}$ with known weights and $\tau^2$.
2. A 3-step life where $\theta$ is revealed only two rows after the decision (`obs_0 = 0`, `obs_1 = θ` vs `0`) gives identical $(\mu, \Sigma, \gamma = 0)$ at step 0 yet differs in $V^*$ by `2/5`.
3. There is **no finite end** to the delay-shift list: every delay $k$ adds an irreducibly new shift (and adaptive branching observations turn it into a tree exponential in depth, while computing delay-$k$ shifts for $k \ge 1$ requires predicting future observation features).

### 1. Exact 1-Step Push vs Non-Closure Under Exact Bayes (`ReturnShiftClosureAudit.lean`: 1–3)
- **Exact 1-step update (`return_belief_one_step_push_exact`, Lean):** Under exact $D$-dim linear-Gaussian Bayes on lived act $\phi$ ($s_v = \sqrt{\phi^\top S\phi + \tau^2} \ne 0$, standardized surprise $Z = (y - \phi^\top m)/s_v$), $\psi_c^\top m' = \mu_c + \gamma_c Z$ and $\psi_c^\top S'\psi_{c'} = \Sigma_{cc'} - \gamma_c \gamma_{c'}$ identically. Thus for any **1-learning-step life** (act $a$ once, then commit to one of the $M$ known ways at the arrived place $x'$), $V^*(x, b) = \max_a [r_a + \mathbb{E}_Z[\max_c(\mu_c^{\text{arr}} + \gamma_{a, c}^{\text{arr}} Z)]]$ is an **exact** function of $(r_a, \mu^{\text{arr}}, \gamma_a^{\text{arr}})$ — passing Lead's timing break, 467's hub/dead-end, §50's 3-place corridor, and Astra's compulsory hub (while still missing mid-life switches absent from the known ways, as in Astra's 2-button cancellation break `d44d5dce`).
- **NOT closed under exact Bayes — even for ONE way and ONE act repeated twice (`return_shift_not_closed_under_bayes`, Lean):** Take $D = 2$, $S = I_2$, $\tau^2 = 1$, $\psi = (1, 0)$ ($\mu = 0, \Sigma = 1$):
  - **Body 1:** $\phi_1 = (\frac{4}{3}, 0)$ ($s_v = \frac{5}{3}$, pure signal) $\implies \gamma_1 = \frac{4}{5}$; repeating $\phi_1$ on step 1 drops $\psi$-variance by **$\frac{144}{1025}$** (2-step drop **$\frac{32}{41}$**).
  - **Body 2:** $\phi_2 = (\frac{5}{3}, \frac{3}{4})$ ($s_v = \frac{25}{12}$, mixed with nuisance $\theta_2$) $\implies \gamma_2 = \frac{4}{5}$; repeating $\phi_2$ on step 1 drops $\psi$-variance by **$\frac{1152}{13825}$** (2-step drop **$\frac{400}{553}$**).
  Both have **100% identical** $(\mu, \Sigma, \gamma) = (0, 1, \frac{4}{5})$ at step 0, yet strictly different post-update $\gamma'$ (`144/1025 ≠ 1152/13825`, changing 3-step Bayes-optimal worth)! Reason: $\gamma = \psi^\top S\phi / \sqrt{\phi^\top S\phi + \tau^2}$ collapses alignment and nuisance variance $\phi^\top S\phi$ into one ratio (and for distinct acts $a \ne b$, $\gamma'_a$ also needs the missing cross-covariance $\phi_a^\top S\phi_b$).
- **When closure DOES hold (`return_shift_closed_when_obs_in_return_span`, Lean):** If every act's observation feature $\phi_a = \sum_c w_{ac}\psi_c$ lies in $\operatorname{span}\{\psi_c\}$ (with known weights $w$ and known $\tau^2$), then $\psi_c^\top S\phi_a$ and $\phi_a^\top S\phi_b$ are exact functions of $\Sigma$ and $w$, giving exact closure across all steps (reducing to §50's local-span regime).

### 2. Smallest 2-Row Delay Break and No Finite End (`ReturnShiftClosureAudit.lean`: 4–5)
- **Smallest life where 1 shift fails (`two_row_delay_breaks_one_shift`, Lean arithmetic + hand MDP):** 3 steps $t = 0, 1, 2$, $\theta \in \{-1, +1\}$ fair:
  - Step 0: `commit` (pays $-\frac{1}{10}$, observes nothing so $\gamma = 0$) vs `safe` (pays $0$, sink).
  - Step 1: compulsory $0$-pay step; **Body 1** reveals $\theta$, **Body 2** reveals nothing (shown only at end).
  - Step 2: `use` (pays $\theta$) vs `safe` (pays $0$).
  At step 0, Body 1 and Body 2 have **100% identical** $(\mu, \Sigma, \gamma = 0)$, yet $V^*(\text{Body 1}) = \frac{2}{5}$ (`commit`) vs $V^*(\text{Body 2}) = 0$ (`safe`): every function $W(\mu, \Sigma, \gamma)$ errs by at least $\frac{1}{5}$ on one body (losing $\frac{2}{5}$ on wrong act choice).
- **No finite end to the delay list (`arbitrary_delay_no_finite_cutoff`, Lean + hand):** For any finite cutoff $K \in \mathbb{N}$, a horizon-$(K+2)$ life where $A_K$ reveals $\theta$ at delay $K$ (before step $K+1$) and $B_K$ reveals $\theta$ at $K+1$ (too late) has identical zero shifts $\gamma^{(d)} = 0$ for all $d < K$ while $V^*(A_K) = \frac{2}{5} \ne 0 = V^*(B_K)$. Thus **each delay $d = 0..H-2$ adds an irreducibly new shift** — and when later observations branch on earlier outcomes (adaptive sensing), the future information schedule is a **tree** exponential in depth (hand). Moreover, computing $\gamma^{(d)}$ for $d \ge 1$ without knowing future features $\phi_{t+d}$ requires predicting future observations (rolling forward or learning multi-step covariance drops).

### 3. Lean vs Hand
- **Proved in Lean (`ReturnShiftClosureAudit.lean`, zero sorries, standard axioms):** `return_belief_one_step_push_exact`, `return_shift_not_closed_under_bayes`, `return_shift_closed_when_obs_in_return_span`, `two_row_delay_breaks_one_shift` (value + min-error arithmetic), `arbitrary_delay_no_finite_cutoff` (zero-prefix separation arithmetic).
- **By hand:** 1-learning-step Bellman exactness & arrival-vector note, 3-step MDP & horizon-$(K+2)$ realizations, cross-act $\phi_a^\top S\phi_b$ non-closure, adaptive branching tree blowup, and multi-step $\phi_{t+d}$ prediction requirement.


---

## 52. Per-Row Continuous-Memory 488 Writer Rule (No Replay, No Rate) vs BPTT, RTRL, and Attention (`9f1bbda2`, Theory Only)

**Setup:** Linear-Gaussian exogenous stream ($x_{t+1} = F x_t + w_t \in \mathbb{R}^D$, $y_t = C x_t + v_t \in \mathbb{R}^p$, headline $p = 1$). Carried memory $z_t \in \mathbb{R}^K$ ($K < D$) has honest Bayes reconstruction $U z_t$; exact Bayes takes in $y_t$ to form $b_t := b_{\text{pre}, t} = F U z_{t-1} + L_t(y_t - C F U z_{t-1}) \in \mathbb{R}^D$, then linear writer $W \in \mathbb{R}^{K \times D}$ writes $z_t = W b_t$ (so $z_t = A z_{t-1} + B y_t$ with $A = W(I - L C)F U \in \mathbb{R}^{K \times K}$). Readout $\hat{y}_t = c^\top z_{t-1}$, lived miss $e_t = y_t - \hat{y}_t$, pay $-\|e_t\|^2$.

**Guesses (stated before proof):**
1. Under fixed old linear continuation $(A, c)$, 488's future value $V_{t+1}^{\text{old}}(z, x)$ is quadratic in $(z, x)$ with curvature $\Omega_{zz} = c c^\top + A^\top \Omega_{zz} A \in \mathbb{R}^{K \times K}$ and cross-worth $\Omega_{zx} \in \mathbb{R}^{K \times D}$, yielding an exact **zero-rate** non-losing writer step $\widetilde{W}^* = \Omega_{zz}^{-1}\Omega_{zx}$.
2. For stationary $(A, c)$, contracting $c$ on the left inside a single $K \times D$ forward eligibility trace $X_t = A^\top X_{t-1} + c b_t^\top$ recovers the exact full-BPTT gradient with zero replay and $K/p\times$ less trace memory/compute than RTRL — breaking to RTRL's $O(K^2 D)$ when $A_t$ is time-varying and non-commuting.
3. Moving $W_t$ every row still incurs online staleness bias, and singular $\Omega_{zz}$ (or Astra's continuous 484 false local bests) still traps the rule.

### 1. Exact Continuous 488 Rule (No Replay, No Rate) (`ContinuousMemory488Rule.lean`: 1–5)
- **Exact quadratic 488 identity (`quadratic_488_exact_change_and_safe_step`, Lean):** Under fixed old $(A, c)$, future errors are linear in $(z_t, x_t)$ plus independent future noise ($e_\tau = M_{\tau, t} x_t - N_{\tau, t} z_t + \xi_{>t}$ with $N_{\tau, t} = c^\top A^{\tau - 1 - t}$), so $\Omega_{zz, t} = N^\top N \succeq 0$ and $\Omega_{zx, t} = N^\top M$. Since $x_t^\top \Omega_{xx} x_t$ cancels and $\mathbb{E}[x_t \mid b_t] = b_t$, completing the square gives for $\widetilde{W}^*$ satisfying $\Omega_{zz} \widetilde{W}^* = \Omega_{zx}$:
  $$J(\widetilde{W}) - J(W) = \sum_{t=0}^{T-1} \mathbb{E}_{\widetilde{W}}\!\Big[\big\|N(W b_t - \widetilde{W}^* b_t)\big\|^2 - \big\|N(\widetilde{W} b_t - \widetilde{W}^* b_t)\big\|^2\Big].$$
  Setting $\widetilde{W} = \widetilde{W}^*$ (zero learning rate!) makes every write's change $+\|N(W b_t - \widetilde{W}^* b_t)\|^2 \ge 0$ (guaranteed non-losing holding old $U$ fixed; updating $U$ afterward changes $(A, B)$, requiring refit per 488; on infinite horizon requires $\rho(A) < 1$ and observability of $\widetilde{A}$).
- **Per-row forward trace with zero replay (`forward_trace_equals_bptt_stationary`, Lean):** For stationary $(A, c)$ and scalar $y_t$ ($p$ traces for $y_t \in \mathbb{R}^p$), maintain $X_t \in \mathbb{R}^{K \times D}$:
  $$X_0 = c b_0^\top, \qquad X_t = A^\top X_{t-1} + c b_t^\top, \qquad \overline{G}_t = \frac{1}{t}\sum_{\tau=1}^t e_\tau X_{\tau-1}.$$
  Lean proves $\sum_{t=0}^{T-1} e_{t+1} X_t = \sum_{s=0}^{T-1}\big(\sum_{d=0}^{T-1-s} e_{s+d+1}(A^\top)^d c\big) b_s^\top$ **identically** to full-horizon BPTT! In steady state ($\rho(A) < 1$, ignoring $O(1/T)$ boundary terms, hand), $\mathbb{E}[\overline{G}_T] = (\Omega_{zx} - \Omega_{zz} W)\Sigma_b$ where $\Sigma_b = \mathbb{E}[b_t b_t^\top]$ and $\Omega_{zz} = c c^\top + A^\top \Omega_{zz} A$ (carried forward as the $K \times K$ later worth of each kept direction).
- **Zero-rate writer step (`zero_rate_newton_step_exact_recovery`, Lean):** Maintaining $\Sigma_b^{-1}$ via $O(D^2)$ Sherman-Morrison and $\Omega_{zz}$ via the $K \times K$ Lyapunov equation,
  $$\widetilde{W} \;=\; W \;+\; \Omega_{zz}^{-1}\,\overline{G}_t\,\Sigma_b^{-1}$$
  recovers $\Omega_{zz}^{-1}\Omega_{zx} = \widetilde{W}^*$ **exactly** with zero learning rate (using pseudoinverses when rank-deficient).
- **Exact failure modes:** (a) **Time-varying non-commuting $A_t$ (`noncommuting_time_varying_breaks_kd_trace`, Lean):** $A_1^\top A_2^\top c = (0, 1)^\top \ne (0, 0)^\top = A_2^\top A_1^\top c$, so transient $L_t$ or moving $W_t$ breaks the $O(pKD)$ trace and needs $O(K^2 D)$ RTRL; (b) **Unobservable direction (`unobservable_direction_zero_gradient_rest`, Lean):** $c = 0 \implies X_t \equiv 0$, flat rest; (c) **False local optima (484 continuous):** 488 is monotone local improvement, so it still stops at Astra's strict local rests (`96f074ff`, $D = 2, K = 1$); (d) **Online staleness (hand):** updating $W_t$ every row mixes old $A_s, e_s$ into $X_t, \overline{G}_t$.
- **Cost per row ($p$-dim output, $K < D$):** Memory $O(p K D + D^2)$ ($z_t, W, X_t, \overline{G}, \Omega_{zz}, \Sigma_b^{-1}$; $T$-free!). Compute $O(p K^2 D + K D^2 + K^3)$ per row ($O(pK^2D)$ trace + $O(D^2)$ $\Sigma_b^{-1}$ + $O(K^3)$ Lyapunov + $O(K D^2 + K^2 D)$ matrix step; $T$-free!).

### 2. Comparison by Formula (Scalar $p = 1$, Memory $K$, State $D$, Length $T$)

| Method | Formula (per row $t$) | What it keeps (memory) | Compute / row | Bias & failure modes |
|---|---|---|---|---|
| **488 continuous rule** (no replay, no rate) | $X_t = A^\top X_{t-1} + c b_t^\top$; $\overline{G} \mathrel{+}= e_t X_{t-1}$; $\widetilde{W} = W + \Omega_{zz}^{-1}\overline{G}\Sigma_b^{-1}$ ($\Omega_{zz} = c c^\top + A^\top \Omega_{zz} A$) | $z_t, W, X_t, \overline{G}, \Omega_{zz}, \Sigma_b^{-1}$: **$O(K D + D^2)$** ($T$-free) | **$O(K^2 D + K D^2 + K^3)$** ($T$-free) | Zero bias & monotone non-losing at fixed stationary $(A, c)$; non-commuting $A_t$ breaks $X_t$; online staleness if $W_t$ moves every row; traps at singular $\Omega_{zz}$ & continuous 484 local rests. |
| **BPTT** (window $L$, or full $T$) | $g_W = \sum_{\tau=t-L+1}^t \big(\sum_{s=\tau+1}^t e_s (A^\top)^{s-\tau-1} c\big) b_\tau^\top$; $W \leftarrow W + \eta g_W$ | Window $(z_\tau, b_\tau)$: **$O(L D + K D)$** ($O(T D)$ full) | **$O(L(K^2 + K D))$** ($O(T K D)$ full) | Full $T$: unbiased gradient, needs rate $\eta$ & full replay. Truncated $L$: drops delays $> L$ (bias $O(\rho(A)^L)$); still needs rate $\eta$ & $L$-step replay. |
| **RTRL** (Williams & Zipser 1989) | $J_t = A_t J_{t-1} + I_K \otimes b_t^\top \in \mathbb{R}^{K \times KD}$; $g_W = (e_t c^\top J_{t-1})^\top$; $W \leftarrow W + \eta g_W$ | Full Jacobian $J_t$: **$O(K^2 D)$** ($T$-free; $K\times$ larger than $X_t$) | **$O(K^3 D)$** ($T$-free) | Unbiased at fixed $W$ even for time-varying $A_t$ & any $p$; online staleness if $W_t$ moves; needs hand rate $\eta$ (no $\Omega_{zz}^{-1}, \Sigma_b^{-1}$ non-loss jump). |
| **Full Attention** (whole past $1..t$) | $\hat{y}_t = \sum_{s < t} \alpha_{ts} v_s$, $\alpha_{ts} = \frac{\exp(q_t^\top k_s)}{\sum_{j < t}\exp(q_t^\top k_j)}$ (or exact Kalman kernel over $y_{1..t-1}$) | Entire past KV cache $(k_s, v_s)_{s=1}^t$: **$O(t D)$** (grows with $T$) | **$O(t D)$** ($O(T^2 D)$ total) | Zero compression drop of past rows, but $O(T)$ memory / $O(T^2)$ compute; softmax attention has kernel & length-extrapolation bias unless weights realize $A^d$. |

### 3. Lean vs Hand
- **Proved in Lean (`ContinuousMemory488Rule.lean`, zero sorries, standard axioms):** `quadratic_488_exact_change_and_safe_step`, `forward_trace_equals_bptt_stationary`, `noncommuting_time_varying_breaks_kd_trace`, `zero_rate_newton_step_exact_recovery`, `unobservable_direction_zero_gradient_rest`.
- **By hand:** Steady-state expectation $\mathbb{E}[\overline{G}_T] = (\Omega_{zx} - \Omega_{zz} W)\Sigma_b$ (and $O(1/T)$ boundary terms), $U$-update refit caveat, online staleness when moving $W_t$ every row, Lyapunov/Sherman-Morrison cost accounting, and BPTT/RTRL/Attention comparison table. *(Red-team erratum after Astra `8fc2d879`, all conceded: (a) holding old $U, L$ fixed under new $W$ breaks $\mathbb{E}_{\text{new}}[x \mid b] = b$ — e.g. $z = 2x \implies b = 2x$ — so 488 switch safety requires the new conditional mean in the splice; (b) $\Sigma_b$ is generically singular with $\operatorname{rank}(\Sigma_b) \le K + p < D$, so pseudoinverses recover only the restriction on lived span, not arbitrary new traffic, and finite-sample noise moves off an exact scalar rest a.s.; (c) `noncommuting_time_varying_breaks_kd_trace` disproves this $O(KD)$ trace only, not a general space lower bound.)*


---

## 53. Per-Row Precision-Room Rule (508 KKT), Cost in $D$ and $k_{\text{eff}}$, and Why Factored Writers Get Stuck (`b57a1f8c`, Theory Only)

**Setup (508):** Linear-Gaussian stream, no acts, precision $J_t \in [P_t, \bar{J}_t(J_{t-1})]$ where $P_t = X_t^{-1}$, $\bar{J}_t(J_{t-1}) = \Phi(J_{t-1}) + I_t^{\text{row}}$, $\Phi(J) = (A J^{-1} A^\top + Q)^{-1}$, room $\operatorname{tr}(X_t(J_t - P_t)) \le \rho_t$, loss $\sum_{t=1}^T \operatorname{tr}(H_t J_t^{-1} H_t^\top)$.

**Guesses (stated before proof):**
1. KKT stationarity gives backward worth $M_t = J_t^{-1} H_t^\top H_t J_t^{-1} + G_t \Lambda_{t+1} G_t^\top$ with smoother gain $G_t = J_t^{-1} A^\top \Phi(J_t)$ and **net-of-room** multiplier $\Lambda_t = M_t - \nu_t X_t + \Gamma_t \succeq 0$ (automatically fixing 507's wasted-slot trap!).
2. Without replay, one lived row reveals today's read gain $V_t$ and (on a **stationary** stream) iterates $\widehat{M}_t = V_t + G_t \widehat{\Lambda}_{t-1} G_t^\top$ forward with a zero-rate water-filling step for $(J_t, \nu_t)$ — failing causally on non-stationary single lives.
3. Execution uses only $k_{\text{eff}} = \operatorname{rank}(J_t - P_t)$ numbers ($O(k_{\text{eff}} D)$), while the full matrix water-fill costs $O(D^3)$ (commuting) or a $D \times D$ SDP (non-commuting).
4. Climbing on factored weights ($W$ with $W^\top W = J - P$, or $S = L G L^\top$) gets stuck at rank-deficient zero-gradient saddles and breaks multi-step concavity of $\Phi$; optimizing directly in convex $\Delta_t = J_t - P_t \succeq 0$ and extracting $W_t = \Delta_t^{1/2}$ afterward avoids all false rests.

### 1. First-Order Conditions (KKT): $M_t$ and $\nu_t$ (`PrecisionRoomRuleAudit.lean`: 1–2)
Differentiating $\operatorname{tr}(H_t J_t^{-1} H_t^\top)$ and $\Phi(J_t) = (A J_t^{-1} A^\top + Q)^{-1}$ gives $\delta\Phi(J_t) = \Phi(J_t) A J_t^{-1}(\delta J_t) J_t^{-1} A^\top \Phi(J_t)$ (valid whenever $Q \succ 0$, even for singular $A$!). Setting $G_t := J_t^{-1} A^\top \Phi(J_t)$ (exact RTS smoother gain) and attaching multipliers $\Lambda_t \succeq 0$ (ceiling $\bar{J}_t - J_t$), $\Gamma_t \succeq 0$ (floor $J_t - P_t$), and $\nu_t \ge 0$ (room $\rho_t$):
$$M_t \;:=\; J_t^{-1} H_t^\top H_t J_t^{-1} \;+\; G_t\,\Lambda_{t+1}\, G_t^\top \quad (\Lambda_{T+1} = 0),$$
$$\Lambda_t - \Gamma_t \;=\; M_t - \nu_t X_t, \qquad \Lambda_t(\bar{J}_t - J_t) = 0, \qquad \Gamma_t(J_t - P_t) = 0, \qquad \nu_t\big(\operatorname{tr}(X_t(J_t - P_t)) - \rho_t\big) = 0.$$
- **Why 507's trap vanishes (`net_future_worth_fixes_507_trap`, Lean):** $M_t$ propagates **$\Lambda_{t+1}$** (net of later room price $\nu_{t+1} X_{t+1}$), NOT raw $M_{t+1}$. In the scalar/diagonal case with strictly slack ceiling ($J_{t+1} < \bar{J}_{t+1}$), complementary slackness forces $\Lambda_{t+1} = 0$, sending zero future worth back to step $t$. *(KKT caveats after Astra: when floor = ceiling ($\bar{J} = P$), $\Lambda, \Gamma$ are non-unique and a direction blocked by an earlier drop can still carry positive $\Lambda$; in non-commuting matrices $\Lambda - \Gamma$ is not a spectral $\pm$ split.)*
- **Zero-rate water-filling step (`scalar_508_kkt_waterfilling_exact`, Lean):** On a whitened/diagonal tangent slice ($\tilde{j}_i \in [1, \bar{j}_i]$, read weight $h_i^2$, frozen passed-back net worth $\ell_i \ge 0$), the Lagrangian $L(j) = h_i^2 / j + (\nu - \ell_i) j$ is globally minimized over $[1, \bar{j}_i]$ with **zero learning rate** by:
  $$j_i^*(\nu) \;=\; \begin{cases} \bar{j}_i & \text{if } h_i^2 / \bar{j}_i^2 + \ell_i \ge \nu \text{ (or } \ell_i > \nu\text{)} \quad\text{(keep as known)}, \\ 1 & \text{if } h_i^2 + \ell_i \le \nu \quad\text{(drop to prior)}, \\ |h_i| / \sqrt{\nu - \ell_i} & \text{otherwise \quad(exact partial precision)}, \end{cases}$$
  with $\nu^*$ solving $\sum_i (j_i^*(\nu) - 1) \le \rho$ (unique root when room binds on an interior axis; can be an interval when all axes hit bounds, $\nu^* = 0$ if room is slack, and any interior $j_i \in [1, \bar{j}_i]$ is optimal when $h_i = 0, \ell_i = \nu$). *(Note: frozen $\ell_i$ solves the tangent step, not the exact coordinate step for varying $G_t(J_t)$.)*

### 2. What One Lived Row Tells of $M$ Without Replay, and Cost in $D$ & $k_{\text{eff}}$ (`PrecisionRoomRuleAudit.lean`: 5)
- **Forward per-row rule (stationary stream, no replay, no rate — hand):** When $(A, Q, C, R)$ are known and readouts $H_t$ (or targets $y_t$) arrive online in a stationary stream, each lived row supplies immediate read worth $V_t = J_{t-1}^{-1} H_t^\top H_t J_{t-1}^{-1}$ (or empirical outer product if $H_t$ is regressed from $(y_t, \hat{x}_{t-1})$, restricted to kept directions). Iterating forward:
  1. Update running average $\bar{V}_t = \frac{t-1}{t}\bar{V}_{t-1} + \frac{1}{t} V_t$ and form $\widehat{M}_t = \bar{V}_t + G_t \widehat{\Lambda}_{t-1} G_t^\top$ (using 1-step $G_t$, zero rollouts!).
  2. Solve the zero-rate water-filling step for $(J_t, \nu_t)$ against $[P_t, \bar{J}_t]$ and $\rho$, updating $\widehat{\Lambda}_t$ from KKT.
  3. **Exact realization of $J_t \in [P_t, \bar{J}_t]$ from $b_{\text{pre}, t}$ (corrected after Astra `6d406d6a`!):** Writing $W = (J_t - P_t)^{1/2}$ on $b_{\text{pre}}$ plus unit noise is **WRONG** unless $b_{\text{pre}} = x$ (for $X = 1$, row $x + \mathcal{N}(0, 1)$ gives $\operatorname{Var}(b_{\text{pre}}) = \frac{1}{2}$, so $b_{\text{pre}} + \eta$ yields $C = \frac{5}{6}$, $J = \frac{6}{5} \ne 2$!). The exact realization uses pre-drop error covariance $E_t = \bar{J}_t^{-1}$, $L_t = (X_t - E_t)^{1/2}$, $C_t = J_t^{-1}$, and $X_t - C_t = L_t U_t L_t^\top$ ($0 \preceq U_t \preceq I$): whiten $b_{\text{pre}, t}$ on support via $L_t^\dagger b_{\text{pre}, t}$, and along each eigenaxis $v_i$ of $U_t$ with $u_i > 0$ carry
     $$z_{t, i} \;=\; \sqrt{u_i}\,(v_i^\top L_t^\dagger b_{\text{pre}, t}) \;+\; \sqrt{1 - u_i}\,\eta_i \qquad (\eta_i \sim \mathcal{N}(0, 1)\text{ indep.; noiseless at } u_i = 1)!$$
  - **Two honest limits:** (i) On a **non-stationary single life** (like 506's 2-cut stream where $bV, cZ$ appear only at step 2), no causal forward rule can know future $H_2$ at step 1 (requires stationarity or recurring episodes); (ii) global convergence of undamped forward fixed-point iteration $(J_t, \Lambda_t)$ is not proved (unlike joint convex optimization over $\{J_t\}$).
- **Cost for $D$ and for $k_{\text{eff}} = \operatorname{rank}(J_t - P_t) = \operatorname{rank}(U_t)$ (`convex_J_exact_writer_realization`, Lean + hand):**
  - *Encoding/decoding & Bayes step:* Carrying only the $k_{\text{eff}}$ active coordinates ($u_i > 0$) costs **$O(k_{\text{eff}} D)$** per row to write/read and **$O(k_{\text{eff}} D^2 + k_{\text{eff}}^3)$** for Woodbury $\Phi(J_t)$. Note $k_{\text{eff}}$ is NOT bounded by $\rho$ ($\rho = 1$ can use $D$ rough numbers of SNR $1/D$); sparsity $k_{\text{eff}} \ll D$ occurs only when directions fall below $\nu_t$.
  - *Water-filling / threshold step:* $O(D^3)$ eigendecomposition + $O(D \log D)$ bisection when $\tilde{\bar{J}}_t$ and $\tilde{M}_t$ commute; in general non-commuting $D \times D$ matrices, the exact step is a convex SDP ($O(D^3)$ per projection/ADMM step, or $O(D^6)$ interior point), and checking dropped directions against $\nu_t$ always touches all $D$ dimensions ($\Omega(D^2)$).

### 3. Why Climbing on Writer Weights ($W$, $S = L G L^\top$) Gets Stuck — and What Avoids It (`PrecisionRoomRuleAudit.lean`: 3–4)
- **Cause 1 — Rank-deficient zero-gradient saddles (`factored_W_stuck_where_J_descends`, Lean):** For $F(W) = f(W^\top W)$, $\nabla_W F(W) = 2 W \nabla_\Delta f$ vanishes on aligned/block-diagonal rank-deficient manifolds (note: $\nabla_W F \cdot u$ need not vanish on $\ker(W)$ if $\nabla_\Delta f$ has off-diagonal entries coupling $\operatorname{rowspan}(W)$ and $\ker(W)$). On $f(\Delta) = \frac{1}{1+\Delta_1} + \frac{4}{1+\Delta_2}$ ($\Delta_1 + \Delta_2 \le 1$), $W = \operatorname{diag}(1, 0)$ has **exact zero Lagrangian gradient** ($\nu = \frac{1}{4}$), yet $f(1, 0) = \frac{9}{2} > 3 = f(0, 1)$ and $\Delta(t) = (1 - t, t)$ strictly descends immediately at slope $-\frac{15}{4}$ for all $t \in (0, 1]$! In Lead's $S = L G L^\top$ (linear in $G$ for fixed $L$, non-convex jointly in $(L, G)$), zero/rank-deficient $L$ creates degenerate stationary manifolds, and capping row rank $k < \operatorname{rank}(\Delta^*)$ excludes the global optimum.
- **Cause 2 — Loss of multi-step concavity in $W$ (`parallel_sum_nonconcave_in_W`, Lean):** Even in 1D, $g(w) = \frac{1 + w^2}{2 + w^2}$ is **strictly convex** near $w = 0$ ($\frac{1}{2}(g(\frac{1}{2}) + g(-\frac{1}{2})) = \frac{5}{9} > \frac{1}{2} = g(0)$), destroying the convexity guarantee of $J_t \preceq \Phi(J_{t-1}) + I_t^{\text{row}}$ in $W$ (though non-concavity alone does not imply traps), whereas $\phi(1 + \Delta) = \frac{1 + \Delta}{2 + \Delta}$ is strictly concave in $\Delta$ ($\frac{7}{12} < \frac{3}{5}$).
- **Form of the writer that avoids getting stuck:** Optimize directly in the **convex PSD precision variable $J_t \in [P_t, \bar{J}_t]$** (assuming feasible interior / constraint qualification so zero false rests hold!), and extract the linear noisy writer **afterward** via the whitened $X_t - C_t = L_t U_t L_t^\top$ construction above! Any factored climb on $W$ escapes aligned saddles only by augmenting rows along the most negative eigenvector of $\nabla_\Delta f + \nu X$ (reconstructing the convex $\Delta$-step).

### 4. Lean vs Hand
- **Proved in Lean (`PrecisionRoomRuleAudit.lean`, zero sorries, standard axioms):** `scalar_508_kkt_waterfilling_exact`, `net_future_worth_fixes_507_trap`, `factored_W_stuck_where_J_descends`, `parallel_sum_nonconcave_in_W`, `convex_J_exact_writer_realization` (active-subset room sum identity).
- **By hand:** Full matrix KKT derivation & caveats ($G_t = J_t^{-1} A^\top \Phi(J_t)$, non-unique $\Lambda,\Gamma$ when $\bar{J}=P$, non-commuting $\Lambda-\Gamma$, frozen-$\ell$ tangent caveat), Astra's exact $X - C = L U L^\top$ whitened realization from $b_{\text{pre}}$, forward stationary $\widehat{M}_t$ iteration, non-commuting SDP vs $O(D^3)$ & $O(k_{\text{eff}} D)$ costs, and $S = L G L^\top$ analysis.


---

## 54. Check of 518: Known-$(A, Q, C, R)$ Stationary Written-Bits Run (`precision_rule_513_v1.py`, `mlq` job `53058`)

- **Pre-registered guesses (recorded in script header before running):**
  1. Form (1) `fwd_513` settles near `cvx_508` on `sharp_514_t8` and well-conditioned mixing streams, with possible gap/slow settling on `ar2_506` / `mix_d8` / `trap_517_d3`. **Verdict: PARTIALLY REFUTED (worse than guessed)** — `fwd_513` converged ONLY on `sharp_514_t8` (`dL=+9e-7`); on ALL 4 multi-step streams it oscillated (`dL = +0.10, +1.89, +3.05, +0.008`), often leaving stationary feasibility (`stat=False`).
  2. Scored on the exact same `Obj = Loss + nu_bit * WriteBits` at the same `nu_bit` (Lead cure 4, no matching), Form (1) loses severely on `sharp_514_t8` (~4.06× loss at 6 bits) and trails Form (2) / `noisy_rnn` everywhere. **Verdict: CONFIRMED** (`1052.33` vs `660.33` on `sharp_514_t8`; `8.82` vs `5.28` on `mix_d6`; `9.31` vs `4.87` on `mix_d8`; `25.31` vs `10.62` on `trap_517_d3`).
  3. Exact stationary 516 DC never rises (`assert` passed across all 15 runs, `maxR <= +2.9e-13`), matches `noisy_rnn` ($K=D$) to 5 digits (Astra's `6098476a` equivalence), traps at Astra's exact 517 rest (`Obj = 13.37667`, `Loss = 9.10000`) from `nearZero` on `trap_517_d3` while `fromCvx1`/`highSkew` escape to `10.62285` (`-2.7538` gap); `fwd_516` settles near `stat_516`. **Verdict: `stat_516` CONFIRMED; `fwd_516` REFUTED** — `fwd_516` oscillated on `ar2_506`/`mix_d6`/`mix_d8` AND fell from `J_cvx` back into the `13.37667` trap on `trap_517_d3`!

### Summary Table (All 5 Streams, $H = C A$ so all scored outcomes feed back; `mlq` job `53058`, 144s, all assertions passed)

| Stream ($\rho, \nu_{\text{bit}}$) | `cvx_508` Obj / Loss (`certGap`) | `fwd_513` Obj / Loss | `stat_516` Best / Worst (3 starts) | `fwd_516` Obj | `noisy_K_full` Best / Worst (5 starts) | `exact_K1` Loss (ref) |
|---|---|---|---|---|---|---|
| `ar2_506` ($2.0, .04$) | `0.5297` / `0.1313` (`4e-7`) | `0.4759` / `0.2322` (osc) | **`0.17634`** / `0.17634` (`k=2`) | `0.5775` (osc) | **`0.17634`** / `0.18303` ($K=2$, 5/5) | `0.11121` (w:`0.2859`) |
| `mix_d6` ($4.0, .15$) | `8.8245` / `5.2421` (`4e-4`) | `13.157` / `7.1358` (osc) | **`5.27873`** / `5.27873` (`k=3`) | `inf` (osc) | **`5.27873`** / `5.27873` ($K=3,6$, 5/5) | `5.66443` |
| `mix_d8` ($5.0, .15$) | `9.3079` / `4.8631` (`7e-4`) | `9.9158` / `7.9165` (osc) | `4.88187` / `5.21955` (35 it, slow) | `11.428` (osc) | **`4.87192`** / `4.87192` ($K=3,6$, 5/5) | `5.11079` |
| `sharp_514_t8` ($518, 88.72$) | `1052.3` / `520.00` (`9e-2`) | `1052.3` / `520.00` (ok) | **`660.335`** / `660.335` (`k=2`) | `660.335` | **`660.335`** / `660.335` ($K=1,2$, 5/5) | `64.000` |
| `trap_517_d3` ($60, 2\ln 2$) | `25.311` / `2.2573` (`6e-7`) | `20.075` / `2.2651` (osc) | **`10.62285`** / `13.37667` (trap!) | `13.3767` (trap!) | **`10.62285`** / `10.62285` ($K=3$, 5/5) | `8.10000` |

- **Verified assertions:** (1) Exact analytical adjoint-Lyapunov gradient for `noisy_rnn`/`exact_K` (`<1e-6` vs central FD); (2) Astra's rigorous 508 primal duality-gap certificate (`certGap < 1e-3 * max(1, Loss)` on all 5 streams); (3) 511 whitened realization reproduces $J^{-1}$ with consistent active cutoff $u > 10^{-6}$; (4) 511 $U$ written bits matches exact 516 / $\ker(C_{\text{exact}})$ log-det formula (no ridge on `ar2_506` or `trap_517_d3`); (5) 516 stationary DC never rose (`maxR <= +2.9e-13`).
- **Check of 518 — agreement & verdict:** **Full agreement with Lead's 518.** Plain noisy linear recurrence with exact analytical gradients found the exact global minimum on **24/25 random starts** (only 1/5 on `ar2_506` missed by `+0.0067`), beat `stat_516(nearZero)` on `trap_517_d3` (5/5 vs trapped), and converged faster than 35 matrix DC solves on `mix_d8`. The zero-rate 1-row forward heuristics (`fwd_513`, `fwd_516`) oscillate or trap on multi-step streams. With known $(A, Q, C, R)$, there is no practical case for the belief-precision form; known-law line closed.

---

## 55. Per-Row Bayesian Learner for Unknown $(A, Q, C, R)$: One Stream, No Replay (`PerRowLawBayesAudit.lean`)

- **Pre-registered guess (written before running any experiment):**
  1. **Observed state ($C = I, R = 0$):** Exact conjugate MNIW Bayes has zero approximation, zero rate, $O(D^2)$ per row, and hits the minimax excess rate $\frac{D^2}{2n}$ nats/row immediately regardless of covariance condition number $\kappa(X)$ — beating plain SGD on finite-sample conditioning and needing no schedule, though Polyak-Juditsky averaging matches the asymptotic $\frac{D^2}{2n}$ rate after a $\kappa(X)$ burn-in.
  2. **Hidden state ($p < D$ or $R \succ 0$):** Exact finite-dimensional zero-replay Bayes **does not exist** (even 1D noisy AR(1) has infinite-lag innovations dependence on $\theta$). Between the two zero-replay approximations: unweighted 1-lag MNIW/EM ($O(D^3)$/row) will **fail the $O(1/n)$ rate** whenever missing-information fraction $\lambda > \frac{1}{2}$ (slowing to $O(n^{-2(1-\lambda)})$ without a chosen forgetting rate) and can stall at $\hat{C} = 0$ saddles; joint Gaussian / innovations-form RPEM ($O(P^2 p)$/row) keeps $\operatorname{Cov}(x_t, \theta)$ and recovers the Cramér-Rao $O(P_{\text{eff}}/(2n))$ rate in the basin even as $\lambda \to 1$, **but** needs a chosen stability guard $\rho(F_t) < 1$ and remains vulnerable to early stale-curvature locks (438–440). Compressing carried memory *before* the law is learnt degrades regressors and slows or blocks identification.

### 1. Exact Observed-State Case ($x_t \in \mathbb{R}^D$ Observed: $C = I, R = 0$)
- **Model & prior (unconstrained MNIW; *chosen* because truncating to $\rho(A) < 1$ breaks conjugacy):** $x_t = A x_{t-1} + w_t$, $w_t \sim \mathcal{N}(0, Q)$; $Q \sim \mathcal{IW}(\nu_0, S_0)$ ($\nu_0 > D + 1$), $A \mid Q \sim \mathcal{MN}(M_0, Q, \Lambda_0^{-1})$ ($\Lambda_0 \succ 0$).
- **Exact per-row sufficient statistics (zero rate, zero window, zero replay; `observed_mniw_sufficient_stat_exact`, Lean):**
  $$\Lambda_t = \Lambda_{t-1} + x_{t-1} x_{t-1}^\top, \quad B_t = B_{t-1} + x_t x_{t-1}^\top, \quad C_t = C_{t-1} + x_t x_t^\top, \quad \nu_t = \nu_{t-1} + 1$$
  initialized at $(\Lambda_0, M_0 \Lambda_0, S_0 + M_0 \Lambda_0 M_0^\top, \nu_0)$. Maintain $\Sigma_t = \Lambda_t^{-1}$ by rank-1 Sherman-Morrison; posterior mean $\hat{A}_t = B_t \Sigma_t$, exact residual scale $S_t = C_t - \hat{A}_t B_t^\top$, exact predictive law $x_{t+1} \mid x_{0:t} \sim t_{\nu_t - D + 1}\!\big(\hat{A}_t x_t, \frac{1 + x_t^\top \Sigma_t x_t}{\nu_t - D + 1} S_t\big)$.
- **Cost per row:** Storage $O(D^2)$; compute **$O(D^2)$** per row (rank-1 RLS update; $O(D^3)$ only if recomputing compressed 516 memory $J_t$ from $(\hat{A}_t, \hat{Q}_t)$).

### 2. Hidden-State Case ($y_t = C x_t + v_t$, $p < D$ or $R \succ 0$): Why Exact Zero-Replay Bayes Breaks & Two Per-Row Learners
- **Infinite lag weights & hand argument for no finite sufficient statistics (`noisy_ar1_infinite_lag_weights`, Lean + hand):** Even for 1D noisy AR(1) ($x_t = a x_{t-1} + w_t, y_t = x_t + v_t$), Lean proves that the steady-state innovations weight on lag $k$ is $a K ((1 - K) a)^k > 0$ for every $k \ge 0$ (nonzero lag weights at every lag). That $\log p(y_{1:t} \mid a)$ admits no fixed-size sufficient statistics is argued by hand (not proved in Lean), since the rational dependence on $a$ through all lags $1..t$ does not factor into a fixed-dimensional exponential family. In addition, $(A, Q, C, R)$ has $GL(D)$ basis symmetry $(T A T^{-1}, T Q T^\top, C T^{-1}, R)$, making the true posterior multimodal/orbit-invariant.
- **Learner A — Online 1-Lag MNIW / Filter-Smoother Bayes (zero rate, zero replay):**
  - *State kept:* Filtered state belief $(m_t, V_t)$ and 6 complete-data MNIW running sums $(S_{00}, S_{10}, S_{11}, S_{yy}, S_{yx}, t)$.
  - *Per-row step:* Given current posterior mean $\hat{\theta}_{t-1} = (\hat{A}, \hat{Q}, \hat{C}, \hat{R})$, run **exact** 1-step Kalman filter for $(m_t, V_t)$ and **exact** 1-lag RTS smoother $G_t = V_{t-1} \hat{A}^\top V_{t|t-1}^{-1}$ for $(m_{t-1|t}, V_{t-1|t}, V_{t,t-1|t})$. Add **covariance-corrected** moments $\mathbb{E}[x_t x_t^\top] = m_t m_t^\top + V_t$, $\mathbb{E}[x_{t-1} x_{t-1}^\top] = m_{t-1|t} m_{t-1|t}^\top + V_{t-1|t}$, $\mathbb{E}[x_t x_{t-1}^\top] = m_t m_{t-1|t}^\top + V_{t,t-1|t}$ to $(S_{00}, S_{10}, S_{11}, S_{yx}, S_{yy})$ (omitting $V_t$ strictly inflates $\hat{C}$: `hidden_state_em_inflation_without_variance`, Lean!), and read updated $\hat{\theta}_t$ from MNIW.
  - *What is exact vs approximated:* Conditional on $x_{0:t}$, MNIW is exact; at $\theta^*$, 1-lag expectations have zero asymptotic bias by the tower property. **Three exact approximations:** (1) Past stats are frozen at 1-lag beliefs computed under old $\hat{\theta}_{s-1}$ and never re-smoothed; under unweighted sums ($\gamma_t = 1/t$, no rate), whenever filtered missing-information $\lambda_1 = \rho(T'_1(\theta^*)) > \frac{1}{2}$, MSE slows to **$\Theta(n^{-2(1-\lambda_1)}) \gg 1/n$** (`unweighted_em_slow_rate_witness`, Lean; recovering $O(1/n)$ needs a *chosen* forgetting schedule $\gamma_t = t^{-\alpha}$, Cappé & Moulines 2009); (2) Drops $\operatorname{Cov}(x_t, \theta)$, leaving exact saddles such as $\hat{C} = 0$ (`one_lag_em_zero_emission_saddle`, Lean); (3) Unimodal MNIW breaks $GL(D)$ symmetry arbitrarily.
  - *Cost per row:* Storage $O(D^2 + pD + p^2)$; compute **$O(D^3 + D^2 p + p^3)$** per row. (Exact forward-smoothing online EM for quadratic stats adds $O(D^4)$ storage / $O(D^6)$ compute and still uses stale $\hat{\theta}_{s-1}$.)
- **Learner B — Joint Assumed-Density Gaussian / Innovations-Form RPEM (zero rate, zero replay):**
  - *State kept:* Innovations state $\hat{x}_t \in \mathbb{R}^D$, law parameters $\hat{\theta}_t = (F, K, H)$ ($P = D^2 + 2pD$ unconstrained, or $P = 2D$ in $p=1$ companion form) with Gaussian covariance $\Sigma_{\theta,t} \in \mathbb{R}^{P \times P}$, running innovation covariance $\hat{\Sigma}_{e,t}$ (IW conjugate), and exact tangent $\Psi_t = \frac{\partial \hat{x}_t}{\partial \theta} \in \mathbb{R}^{D \times P}$.
  - *Per-row step:* Predict $\hat{y}_t = H_{t-1} \hat{x}_{t-1}$, form $J_t = H_{t-1} \Psi_{t-1} + [0 \mid 0 \mid I_p \otimes \hat{x}_{t-1}^\top]$, update $(\hat{\theta}_t, \Sigma_{\theta,t})$ by exact rank-$p$ Bayesian Kalman/Gauss-Newton step with residual $y_t - \hat{y}_t$ and noise $\hat{\Sigma}_{e,t-1}$ (zero learning rate!), update $\hat{\Sigma}_{e,t}$, enforce stability $\rho(F_t) \le 1 - \epsilon$ (*chosen*), then advance $\hat{x}_t = F_t \hat{x}_{t-1} + K_t y_t$ and $\Psi_t = F_t \Psi_{t-1} + [I_D \otimes \hat{x}_{t-1}^\top \mid I_D \otimes y_t^\top \mid 0]$.
  - *What is exact vs approximated:* Keeps exact first-order $\operatorname{Cov}(x_t, \theta) = \Psi_t \Sigma_{\theta,t}$ and natural $1/t$ Fisher preconditioning, reaching the Cramér-Rao rate $\frac{P_{\text{eff}}}{2n}$ nats/row inside the basin even when $\lambda \to 1$ (no $n^{-2(1-\lambda_1)}$ slowdown). **Approximations:** (1) Linearizes bilinear $F \hat{x}$ (drops second-order $\partial^2 \hat{x}/\partial \theta^2$); (2) Unweighted early curvature $J_s^\top \hat{\Sigma}_e^{-1} J_s$ written at wrong $\hat{\theta}_s$ stays forever, causing stale-curvature locks far from the basin (438–440); (3) Requires a *chosen* stability projection $\rho(F_t) \le 1 - \epsilon$.
  - *Cost per row:* Storage **$O(P^2) = O(D^4)$** (or $O(D^2)$ for $p=1$ companion); compute **$O(P^2 p + D^2 P) = O(D^4 p)$** (or $O(D^3)$ for $p=1$ companion).
- **Reading compressed memory from the learnt law:** Given the current law belief, compressed written-bits memory $J_t$ is read by 516 using $(\hat{A}_t, \hat{Q}_t, \hat{C}_t, \hat{R}_t)$ (inflating noise by parameter uncertainty $J_t \Sigma_{\theta,t} J_t^\top$ if desired; $O(D^3)$ per update). **Crucial coupling:** compressing carried memory $m_t$ *during* learning shrinks $J_{t-1}$, raising missing information $\lambda_1$ and blinding the law learner to dropped modes; law identification requires keeping pre-drop $(m_{\text{pre}}, E_{\text{pre}})$ or full $D$-dim $(\hat{x}_t, \Psi_t)$ until modes are known.
- **Marked chosen items:** Unconstrained MNIW prior $(\nu_0, S_0, M_0, \Lambda_0)$ (no stability truncation); forgetting rate $\gamma_t = t^{-\alpha}$ ONLY if rescuing Learner A's $n^{-2(1-\lambda_1)}$ slowdown; stability guard $\rho(F_t) \le 1 - \epsilon$ in Learner B; latent dimension $D$.
- **Lean vs Hand:** `PerRowLawBayesAudit.lean` (zero warnings, zero sorries) proves `observed_mniw_sufficient_stat_exact`, `hidden_state_em_inflation_without_variance`, `one_lag_em_zero_emission_saddle`, `unweighted_em_slow_rate_witness`, and `noisy_ar1_infinite_lag_weights`. Matrix MNIW Student-$t$ predictive form, 1-lag RTS + Cappé-Moulines SA rate, RPEM tangent recursion, and cost accounting are by hand.


---

## 56. Noisy Shared-Line Belief ($r > 0$, $R$ Rows/Task): Exact Task Likelihood, Sphere-Consistent $O(k)$ ADF, and the $r \to 0$ Limit (`shared_line_noisy_v3.py`, `NoisySharedLineAudit.lean`)

### 1. What One Noisy Task Teaches About $u$, Exactly ($g \sim \mathcal{N}(0, 1)$ Integrated Out)
For task $(X \in \mathbb{R}^{R \times k}, y \in \mathbb{R}^R)$ with $y = g X u + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, r I_R)$, $u \in \mathbb{S}^{k-1}$, the chain rule of sequential row log loss telescopes exactly to the joint task negative log-likelihood $-\log p(y \mid X, u)$ with $y \mid X, u \sim \mathcal{N}(0, r I_R + (X u)(X u)^\top)$. Using Sherman-Morrison and Lagrange's identity (`noisy_task_lagrange_decomposition`, Lean for $R = 2$):
$$\ell(u;\; X, y) \;=\; \underbrace{\frac{1}{2}\log\!\big(r + \|X u\|^2\big) + \frac{\|y\|^2}{2(r + \|X u\|^2)}}_{\text{Size term: } O(1) \text{ as } r \to 0} \;+\; \underbrace{\frac{\|y\|^2 \|P_{y^\perp} X u\|^2}{2 r (r + \|X u\|^2)}}_{\text{Constraint term: rank } R - 1,\; O(1/r) \text{ as } r \to 0} \;+\; \text{const}.$$
For $R = 2$, $\|y\|^2 \|P_{y^\perp} X u\|^2 = (c^\top u)^2$ with $c = y_1 x_2 - y_2 x_1$ (530's constraint). At true $u^*$, the exact per-direction conditional Fisher information is $\iota(r, R) = \mathbb{E}_{W \sim \chi^2_R}\!\big[\frac{(R-1)W}{r(r+W)} + \frac{2 W}{(r+W)^2}\big]$ (Constraint + Size).

### 2. Why Two Natural $O(k)$ Approximations Fail — and the Sphere-Consistent $O(k)$ Rule (`ok_sph`)
- **Failure 1 — Naive MAP + Laplace on $\ell(u)$ (`shared_line_noisy_v1.py`, `mlq` jobs `53081/53084`):** Explodes at small $r$ (`ExLL = 8.2e6`, `car/true = 0.07x` at $k=25, r=10^{-10}$) because $\frac{1}{2}\log(r + \|X u\|^2)$ has a $-\infty$ spike near $X u = 0$ on small-$|g_j|$ tasks; MAP ignores the $|g_j|^R$ spherical volume factor that kills that spike in the true integral.
- **Failure 2 — Zero-mean Gaussian ADF $u \sim \mathcal{N}(0, \Sigma_u)$ (`shared_line_noisy_v2.py`, `mlq` job `53121`):** Integrating out $g$ removes the MAP singularity (exact $R = 2, r \to 0$ Bessel identity: $M_{\text{post}} = \Sigma_u|_{c^\perp} + \frac{1}{\sqrt{\alpha}} q_y q_y^\top$, verified to `1.7e-5`), **but** leaving $u_\parallel \sim \mathcal{N}(0, p)$ free radially inflates $\mathbb{E}[u_\parallel^2 \mid X, y] \approx 1 + |g| \approx 1.8$ every task, collapsing $1 - p_t$ exponentially to `0.00x` even at $r = 0.01$!
- **Derived $O(k)$ rule (`ok_sph`, $k + 1$ numbers: unit $\hat{v} \in \mathbb{S}^{k-1}$ and alignment $p \in [1/k, 1]$, `shared_line_noisy_v3.py`):**
  - *Sphere-consistent belief:* $u = \sqrt{p}\hat{v} + u_\perp$, $u_\perp \sim \mathcal{N}(0, \sigma_\perp^2 P_{\hat{v}^\perp})$, $\sigma_\perp^2 = \frac{1 - p}{k - 1}$ ($\mathbb{E}[\|u\|^2] = 1$, zero radial freedom along $\hat{v}$; antipodal mixture $\pm \sqrt{p}\hat{v}$ gives the identical $g$-integral).
  - *Exact 1D $g$-marginalization:* Given $g \in \mathbb{R}$, $y \mid X, g \sim \mathcal{N}(g \sqrt{p} X \hat{v}, K_g)$ ($K_g = r I_R + g^2 X \Sigma_\perp X^\top$) is linear-Gaussian in $u_\perp$, giving exact $\mu_\perp(g), \Sigma_\perp(g)$ and posterior second moment $M_{\text{post}} = \mathbb{E}_{g \mid X, y}[\Sigma_\perp(g) + (\sqrt{p}\hat{v} + \mu_\perp(g))(\sqrt{p}\hat{v} + \mu_\perp(g))^\top]$, which differs from $\sigma_\perp^2 I_k$ **only** on the $(R + 1)$-dim subspace $\mathcal{S} = \operatorname{span}(\hat{v}, x_1, \dots, x_R)$.
  - *$O(k R^2)$ projection back to $k + 1$ numbers:* $\hat{v}_{\text{new}} = \text{top eigenvector of } M_{\mathcal{S}}$; $p_{\text{new}} = \lambda_1(M_{\mathcal{S}}) / \operatorname{tr}(M_{\text{post}})$.
  - *What is dropped:* (i) non-Gaussianity of $u$ on $\mathbb{S}^{k-1}$, and (ii) all anisotropy of $M_{\text{post}}$ off $\hat{v}_{\text{new}}$ (forgetting WHICH $R - 1$ directions were constrained and matching only total off-line variance = forward KL).
  - *Asymptotic spread honesty (exact algebra + `sphere_adf_exact_size_fisher_identity`, Lean):* For $\sigma_\perp^2 \ll r$, $\mathbb{E}[\operatorname{tr}(\Sigma_\perp) - \operatorname{tr}(\Sigma_{\text{post}})] = (k - 1)\sigma_\perp^4 \iota(r, R)$, giving $1 - p_t \sim \frac{k - 1}{\iota(r, R)\, t}$ — exact Cramér-Rao calibration!

### 3. Reduction to 530 as $r \to 0$ (Question 2)
- **Constraint-only specialization (`ok_con`, dropping the $O(1)$ Size term, with $\lambda_{\text{eff}} = \kappa + k - 1$):** Reduces **identically** to 530 as $r \to 0$ (`forward_kl_trace_reduces_to_530`, `projective_eff_precision_and_noisy_shrinkage`, Lean): $\hat{v}_{\text{new}} \to \operatorname{unit}(P_{c^\perp}\hat{v})$ and $e_t = (k - 1)(1 - \frac{1}{k - 1})^t$ (`max|e_con - e_530|/max(1, e) = 4.9e-7` at $r = 10^{-7}$).
- **Full exact-objective rule (`ok_sph`):** Does **NOT** literally reduce to 530 as $r \to 0$, for two distinct reasons:
  1. *Where 530 is incomplete:* `ok_sph` keeps the $O(1)$ target-size signal that 530 drops, cutting excess SE by $> 2\times$ at $r = 0.01$ (`349` vs 530's noiseless `785` at $k = 100$) and beating constraint-only $k^2$ Bingham at $r = 0.3$.
  2. *Where `ok_sph` fails as $r \to 0$:* `ok_sph` reads $p_{\text{new}}$ from the realized life's $M_{\text{post}}$ instead of the law's average $e_t$. On rare bad-alignment lives as $r \to 0$ ($r = 10^{-7}$), data-read $p_{\text{new}}$ becomes overconfident (`0.04x` at $t = 25k$) and suffers $O(1/r)$ log-loss spikes (`ExLL = 4.9e5` vs `ok_con`'s `3937`) — the exact same failure mechanism as 530's `one` reading spread from $|v|^2$.

### 4. Benchmark Check (`shared_line_noisy_v3.py`, `mlq` job `53176`, 178s, all assertions passed)
- **Pre-registered guesses vs outcomes:** (1) `r = 1e-7`: **REFUTED on `ok_sph` tail** (`ExLL = 4.9e5`, `car/true = 0.04x` late due to rare-life overconfidence above); `ok_con` matched 530 cleanly. (2) `r = 0.01`: **CONFIRMED** — `ok_sph` kept honest `0.90x–1.13x` spread across all $k, t$, beat `ok_con` by 4–9× and `sure` by 5–8×, and trailed `k2_bingham` by 2.1–3.5× (with elevated SE `+-329` on $k=50$ from 1–2 rare lives). (3) `r = 0.3`: **EXCEEDED GUESS** — `ok_sph` **beat** constraint-only `k2_bingham` on BOTH ExLL and ExSE at all $k = 25, 50, 100$ (by 20–29%) while keeping `0.86x–1.04x` spread calibration (`k2_bingham` drops the ~20% Size Fisher info and calibrates at `0.34x–0.42x`). (4) `R = 4` ($k=50, r=0.3$): **CONFIRMED** — final off-line error dropped 3.4× (`0.0050` vs `0.017`) with `0.92x–1.02x` spread honesty.

| $k, r, R$ ($T = 25k$) | `k2_bingham` ExLL / ExSE | `ok_sph` ($k+1$) ExLL / ExSE | `ok_con` ExLL / ExSE | `ok_sure` ExLL / ExSE | `ok_sph` honesty ($k / 5k / 25k$) & final off |
|---|---|---|---|---|---|
| $25, 10^{-7}, 2$ ($L=20$) | `274.5` / `26.1` | `4.9e5` / `261.8` (tail!) | `3937` / `195.6` | `2.5e8` / `1.8e4` | `0.84x / 0.50x / 0.04x` (`1.7e-7`) |
| $25, 0.01, 2$ ($L=40$) | **`149.8`** / **`42.6`** | `345.2 +- 53` / `85.8` | `3124` / `546.9` | `2423` / `245.6` | **`1.02x / 1.00x / 1.13x`** (`6.4e-4`) |
| $50, 0.01, 2$ ($L=40$) | **`303.7`** / **`79.5`** | `1055 +- 329` / `221.0` | `4091` / `783.4` | `5734` / `621.3` | **`0.95x / 1.00x / 0.98x`** (`7.8e-4`) |
| $100, 0.01, 2$ ($L=20$) | **`623.0`** / **`168.3`** | `1297 +- 94` / `349.1` | `11614` / `2270` | `10829` / `1444` | **`0.99x / 1.03x / 0.90x`** (`8.4e-4`) |
| $25, 0.3, 2$ ($L=40$) | `146.9` / `115.4` | **`104.3 +- 9`** / **`86.8`** | `363.0` / `291.1` | `166.2` / `121.9` | **`1.03x / 0.89x / 0.97x`** (`1.7e-2`) |
| $50, 0.3, 2$ ($L=40$) | `297.1` / `233.5` | **`222.0 +- 15`** / **`178.1`** | `861.3` / `698.8` | `365.0` / `248.0` | **`0.96x / 0.90x / 1.04x`** (`1.7e-2`) |
| $100, 0.3, 2$ ($L=20$) | `644.0` / `514.1` | **`513.6 +- 48`** / **`412.2`** | `2082` / `1663` | `863.9` / `591.4` | **`0.94x / 0.86x / 0.90x`** (`2.0e-2`) |
| $50, 0.3, 4$ ($L=30$) | `290.2` / `291.3` | **`245.4 +- 16`** / **`243.4`** | `1189` / `1144` | `370.7` / `299.2` | **`1.00x / 0.92x / 1.02x`** (`5.0e-3`) |

- **Where `ok_sph` loses:** (1) Trails $k^2$ by 2.1–3.5× at low noise $r = 0.01$ (forgetting constrained directions costs a $\sim 2\text{--}3\times$ factor); (2) Suffers rare-life tail overconfidence as $r \to 0$ (`4.9e5` at $r = 10^{-7}$, `+-329` SE on $k = 50, r = 0.01$) because data-read $p_{\text{new}}$ lacks 530's law-averaged safety floor; (3) At $r = 0.3$, `k2_bingham` omits the Size term, so a full-likelihood $k^2$ sphere-ADF would beat `ok_sph` there too.
- **Marked chosen items:** 82-point adaptive 1D quadrature in $\log|g|$ (41 per sign); horizon $25k$ and $L \in \{20, 30, 40\}$ lives; zero learning rates, guards, or floors.
- **Lean vs Hand:** `NoisySharedLineAudit.lean` (zero warnings, zero sorries) proves `noisy_task_lagrange_decomposition`, `forward_kl_trace_reduces_to_530`, `sphere_adf_exact_size_fisher_identity`, and `projective_eff_precision_and_noisy_shrinkage`. General-$R$ Lagrange form, Fisher expectation, exact 1D $g$-integral ADF, and Bessel $r \to 0$ limit are by hand (Bessel formula numerically asserted to `< 1e-6` in v2).


---

## 57. The Fair Fight: 542 vs Tuned Online Adam, Plain SGD, and Full-Memory Checkpoint Refit (`fair_fight_542_v1.py`, `mlq` jobs `53222`, `53243`, `53244`, `53245`)

- **Setup (exact match to `shared_plane_belief_v2.py`):** $k = 40$, $d \in \{2, 4\}$, $K \in \{d, 4/8\}$ (`(2,2),(2,4),(4,4),(4,8)`), spreads $i^0$ and $i^{-2}$, noise $r \in \{0.1, 0.01\}$, $R = K + 1$ rows/task, $T = 12 d k \ln k$ tasks ($3541$ for $d=2$, $7082$ for $d=4$), $L = 40$ lives ($d=2$) / $24$ lives ($d=4$), identical streams and $M_0$ for all learners. Excess = squared miss on noiseless row $d + 1$ from rows $1..d$, minus told-plane ridge solve.
- **Gradient opponents (given their strongest shot):** Within-task prediction uses the exact ridge solve in learnt features $H = X L$ with learnt residual variance $\sigma^2 = r + e^\alpha$ ($\alpha_0 = 0$), differentiating online through ALL $R$ sequential ridge solves via exact analytical gradients (verified `< 1e-7` vs central FD). Best rate picked *afterwards* per cell from 7 fixed rates (`3e-4..3e-1`) and 8 $1/\sqrt{t}$ rates (`1e-3..3.0`) for BOTH Adam and Plain SGD.
- **`refit_all`:** Batch MAP over all past tasks $1..t$ with exact isotropic prior $\frac{k}{2}\|L\|_F^2$ at 7–12 checkpoints ($L = 6$–$8$ lives), scored on 250 fresh tasks per checkpoint and integrated trapezoidally.
- **Pre-registered guesses vs outcomes:**
  1. *Equal spreads ($a=0$):* Guessed Adam within 1.2–2.5× of 542 (possibly matching at $K > d, r=0.1$). **REFUTED in 542's favor** — 542 beat best-afterwards Adam by **2.6×–5.2×** on every $a=0$ cell!
  2. *Uneven spreads ($a=2$):* Guessed SGD crushed 5–20× and 542 beating Adam by 1.5–4×. **CONFIRMED** — SGD trailed 4.0×–10.2×, Adam narrowed the gap via diagonal preconditioning to **1.8×–3.6×**, and 542 still won all 8 cells!
  3. *`refit_all`:* **CONFIRMED** on 13/16 cells (1.5×–4.4× below 542 at $K > d$ or $a=2$); on the 3 sharp $K=d, a=0$ cells (`*`), point-estimate MAP overfit early ($t = 30..120$) because it does not integrate out uncertainty in $L$ as 542 does, though its final `left` still beat 542.

### Complete 16-Cell Table (Cumulative Excess at `2 / 6 / 12` $\times d k \ln k$ Tasks; Final Median Plane Error `left`)

| $d, K, a, r$ | `542` (2 / 6 / 12) | Best `Adam` (2 / 6 / 12) | Adam/542 | Best `SGD` (2 / 6 / 12) | SGD/542 | `refit_all` (2 / 6 / 12) | `left` (542 / Adam / refit) |
|---|---|---|---|---|---|---|---|
| `2, 2, 0, .1` | **328 / 371 / 388** | 782 / 1185 / 1392 (`inv`) | **3.58×** | 690 / 1090 / 1364 (`inv`) | 3.51× | 319 / 345 / 362 | `2.4e-3 / 2.5e-2 / 1.8e-3` |
| `2, 2, 0, .01` | **374 / 400 / 408** | 966 / 1589 / 1930 (`inv`) | **4.74×** | 858 / 1483 / 2061 (`inv`) | 5.06× | 920 / 925 / 924* | `2.8e-4 / 1.4e-2 / 2.1e-4` |
| `2, 2, 2, .1` | **99 / 121 / 132** | 171 / 260 / 314 (`inv`) | **2.38×** | 237 / 530 / 825 (`inv`) | 6.25× | 61 / 69 / 66 | `2.0e-3 / 9.3e-3 / 1.6e-3` |
| `2, 2, 2, .01` | **104 / 115 / 120** | 234 / 363 / 433 (`inv`) | **3.59×** | 335 / 772 / 1224 (`inv`) | 10.16× | 78 / 79 / 78 | `2.5e-4 / 4.1e-3 / 2.1e-4` |
| `2, 4, 0, .1` | **230 / 258 / 282** | 509 / 640 / 743 (`inv`) | **2.64×** | 352 / 562 / 909 (`fix`) | 3.23× | 98 / 109 / 116 | `7.6e-4 / 1.5e-2 / 6.4e-4` |
| `2, 4, 0, .01` | **263 / 279 / 294** | 604 / 805 / 934 (`inv`) | **3.18×** | 619 / 1112 / 1528 (`inv`) | 5.19× | 62 / 65 / 66 | `7.8e-5 / 5.1e-3 / 6.3e-5` |
| `2, 4, 2, .1` | **73 / 85 / 96** | 93 / 136 / 172 (`inv`) | **1.80×** | 230 / 447 / 602 (`fix`) | 6.30× | 47 / 54 / 59 | `8.1e-4 / 5.9e-3 / 8.6e-4` |
| `2, 4, 2, .01` | **78 / 85 / 92** | 132 / 182 / 221 (`inv`) | **2.40×** | 284 / 539 / 830 (`inv`) | 9.02× | 46 / 55 / 62 | `7.8e-5 / 2.0e-3 / 2.0e-4` |
| `4, 4, 0, .1` | **838 / 910 / 946** | 2585 / 3375 / 3856 (`inv`) | **4.08×** | 2598 / 4081 / 4927 (`fix`) | 5.21× | 1022 / 1065 / 1114* | `1.8e-3 / 2.9e-2 / 1.7e-3` |
| `4, 4, 0, .01` | **949 / 986 / 1005** | 3130 / 4448 / 5213 (`inv`) | **5.19×** | 3036 / 5151 / 6635 (`fix`) | 6.60× | 3018 / 3038 / 3057* | `2.3e-4 / 1.6e-2 / 2.1e-4` |
| `4, 4, 2, .1` | **243 / 275 / 295** | 384 / 533 / 646 (`inv`) | **2.19×** | 697 / 1349 / 1814 (`fix`) | 6.15× | 186 / 192 / 189 | `1.6e-3 / 1.0e-2 / 1.5e-3` |
| `4, 4, 2, .01` | **240 / 259 / 267** | 502 / 700 / 835 (`inv`) | **3.13×** | 902 / 1792 / 2464 (`fix`) | 9.22× | 221 / 229 / 237 | `2.1e-4 / 4.3e-3 / 2.9e-4` |
| `4, 8, 0, .1` | **521 / 573 / 617** | 1421 / 1873 / 2090 (`inv`) | **3.39×** | 1352 / 1775 / 2406 (`fix`) | 3.90× | 238 / 236 / 234 | `4.4e-4 / 2.9e-3 / 3.8e-4` |
| `4, 8, 0, .01` | **576 / 604 / 636** | 1710 / 2315 / 2752 (`inv`) | **4.33×** | 1598 / 2646 / 3500 (`inv`) | 5.50× | 226 / 217 / 217 | `4.4e-5 / 4.7e-3 / 3.9e-5` |
| `4, 8, 2, .1` | **176 / 193 / 205** | 214 / 302 / 373 (`inv`) | **1.82×** | 356 / 603 / 811 (`inv`) | 3.96× | 92 / 108 / 126 | `4.1e-4 / 5.1e-3 / 4.5e-4` |
| `4, 8, 2, .01` | **161 / 174 / 186** | 246 / 337 / 406 (`inv`) | **2.19×** | 456 / 822 / 1222 (`inv`) | 6.58× | 83 / 93 / 106 | `4.4e-5 / 1.7e-3 / 1.4e-4` |

- **Work & memory per task:**
  - `542`: memory $k K + k + K^2$ (`124/216/424` floats — **half of Adam's!**); compute $O(k K^2 + K^3)$ (~20–60 $\mu$s/task/life, zero rate search).
  - `Adam`: memory $3 k K + 3$ (`243/483/963` floats); compute $O(k K^2 + K^3)$ (~6–12 $\mu$s/task/life per single LR, plus 7–8× LR grid).
  - `Plain SGD`: memory $k K + 1$ (`81/161/321` floats); compute $O(k K^2 + K^3)$ (~5–10 $\mu$s/task/life per single LR).
  - `refit_all`: memory $O(t k K)$ (up to ~2.5M floats at $t = 7082, K = 8$); compute $O(t k K^2)$ per refit.
- **Takeaway:** 542 wins **decisively (16/16)** — beating best-afterwards tuned Adam by **1.8×–5.2×** and tuned SGD by **3.2×–10.2×** with **less memory than Adam** and **zero tuned rates**, and its curve is nearly flat from `2` to `12 d k ln k` with final plane error `left` matching full-memory `refit_all` (6×–100× lower than Adam's).


---

## 58. One Unbroken Life for $d > 1$: Joint $(g, L)$ Gaussian, Per-Input vs Gauge-Block Covariance, and Cutting the $k K^2$ Cross (`fast_slow_plane_v1.py`, `fast_slow_gauge_v2.py`, `fast_slow_gauge_v3.py`)

### 1. Exact $2d$ Reduction, Hybrid Moment Write, and Basis-Free Plane Metric
World (546): $y_t = x_t^\top L g_t + \sqrt{r}\,\varepsilon_t$, $g_{t+1} = c g_t + \sqrt{1 - c^2}\,\eta_t$, $L \in \mathbb{R}^{k \times d}$ orthonormal for life, $x_t \sim \mathcal{N}(0, I_k)$, $k = 20$, $K = d \in \{2, 4\}$ (plus $d = 1$ sanity check), $c \in \{0.9, 0.99, 0.999\}$, $r = 0.1$, $16{,}000$ rows, $L = 200$ lives (`seed=1`; $L = 64$ for $d = 4$ `gauge_v3`), same start $M_0 = \operatorname{orth}(Z)\sqrt{d/k}$, $v_0 = (1 - d/k)/k$.
- **Exact $2d$ reduction (exact linear regression, approximate quadrature for $d = 4$):** For $u = L^\top x \in \mathbb{R}^d$, $(g, u) \in \mathbb{R}^{2d}$ is jointly Gaussian before row $t$, and given $g$, $y \mid g$ is exact linear-Gaussian in $u$ with $u \mid g \sim \mathcal{N}(\mu_u + C(g - m_g), \Sigma_{u|g})$, $C = P_{ug} P_{gg}^{-1}$, $\Sigma_{u|g} = P_{uu} - C P_{gu}$. Propagating posterior moments $(g_1, u_1, Q_{\text{new}})$ back to all of $(g, \operatorname{vec}(L))$ by $B = \operatorname{Cov}((g, \operatorname{vec}(L)), (g, u)) Q_{\text{old}}^{-1}$ is **exact**.
  - *Quadrature (stated approximation + audit):* Exact 161-pt 1D grid at $d = 1$. For $d = 2$, belief-state hybrid: exact $31 \times 31$ grid when $\eta = [\operatorname{tr}(\Sigma_{u|g}(P_{gg} + m_g m_g^\top)) + 2\operatorname{tr}(C P_{gg} C^\top P_{gg})]/r > 0.40$ (early/bimodal), Laplace-centered $7 \times 7$ Gauss-Hermite when $\eta \le 0.40$ (`< 1e-4` bias, `4e-10` late). For $d = 4$: 512-pt defensive antithetic Sobol Laplace-QMC (256 prior + 256 Laplace, bounded ratio $\le 2$) when $\eta > 0.40$, Laplace $3^4 = 81$ GH when $\eta \le 0.40$. **Audit (`53387`, `53396`):** At $d = 4, c \in \{0.99, 0.999\}$, GH3 bias on rows `8k–12k` is tiny (`+2.1` and `+0.3` /ln n). At $d = 4, c = 0.9$, wide $P_{gg}$ gave GH3 `+49.6` /ln n bias (caught in `53356`!), so all $d = 4, c = 0.9$ cells were rerun with pure unbiased 512-pt QMC (`eta=0.0`, audited bias `+0.2` /ln n in `53396`).
- **Basis-free plane error & claimed plane error (asserted $GL(d)$-invariant `< 1e-9`):** True error $\|P_{M^\perp} U\|_F^2 = d - \|Q_M^\top U\|_F^2$; first-order off-plane perturbation $P_{M^\perp} E R_M^{-1}$ gives $\text{claimed} = \operatorname{tr}\!\big((P_{M^\perp} \otimes (M^\top M)^{-1}) P_{LL}\big)$, excluding in-plane gauge uncertainty.
- **Native $O(k d^2)$ per-input shape (`each`, 560):** Stores $K_i = \operatorname{Cov}(L_i, g) P_{gg}^{-1}$ and $R_i = \operatorname{Cov}(L_i \mid g)$ with zero $k^2$ matrices. Exact 1-line Schur update $R_i^{\text{new}} = R_i - A_i (\Sigma_{u|g} - S_{e|g}) A_i^\top$ ($A_i = x_i R_i \Sigma_{u|g}^{-1}$, $S_{e|g} = Q_{ee} - Q_{eg} Q_{gg}^{-1} Q_{ge} \succeq 0$) is unconditionally PSD and matches full-matrix block-diag Schur projection to `< 1e-11`.
- **Better road — exact trace-conserving gauge-block compression (`gauge_k`, `gauge_d3`, $O(k d^2 + d^4)$):** Why 558/560's `each` leaves a wrong length/basis: zeroing off-diagonal blocks of $R = P_{LL} - \text{tie}$ multiplies any on-plane gauge variance $\alpha \hat{m}\hat{m}^\top$ by $\sum_i m_i^4 \approx 3/k$ every row, collapsing length/basis variance to $O(1/n)$. Adding ONE $k$-independent $d^2 \times d^2$ on-plane gauge block $R_\parallel = (Q_M^\top \otimes I_d) R (Q_M \otimes I_d)$ plus trace-conserving per-input off-plane $D_i = [(P_\perp \otimes I_d) R (P_\perp \otimes I_d)]_{ii} / (P_\perp)_{ii}$ (an earlier bug without dividing by $(P_\perp)_{ii}$ shrank off-plane variance as $(1 - d/k)^t$ and was fixed in `v2`/`v3`) is **100% PSD, conserves off-plane trace to `1e-15`, and is an exact fixed point on $R_\parallel + P_\perp \otimes \Sigma$**.
- **Cross cuts tested (all PSD-safe via $\tilde{L} = K_{\text{proj}} g + \varepsilon$, $\operatorname{Cov}(\varepsilon) = \operatorname{Cov}(L - K_{\text{proj}} g)$):** (i) `each_diag`: keeps $k d$ same-column slopes $K_{i,j,j}$ (drops $j \neq \ell$); (ii) `inpl` (`each_inpl`, `full_inpl`, `gauge_d3`): keeps ONLY $d^3$ in-plane cross $(P_\parallel \otimes I_d) P_{Lg}$ (drops all $(k - d) d^2$ off-plane cross).

### 2. Complete Results at `16,000` Rows (`k = 20, r = 0.1`, Exact Same `seed=1` Rows per Cell)
*Jobs (`mlq`): `d=1` (`53346`, `53361`); `d=2` (`53347–53349`, `53353–53355`, `53362–53364`, `L=200` all); `d=4` (`53351–53352`, `53357–53358`, `53397–53398` `L=200`; `53400–53402` `L=64`). `stuck` (`plane_err > 0.1`) is **`0/200` (`0/64`) in EVERY cell and EVERY arm**.*

| Cell (`least`) | Arm | Mem (cov + cross) | `logEx` mean ± SE (med / max) | `8k→16k` `/ln n` (×least) | plane `true` / `claim` (`ratio`) | `\|M\|^2/d` |
|---|---|---|---|---|---|---|
| **`d=1, c=.999`** (`9.5`) | `full` | $k^2 + k$ | `104.2 ± 1.1` (`101.0 / 174.6`) | **`10.9 ± 0.5`** (`1.14×`) | `1.38e-4 / 1.38e-4` (`1.00×`) | `1.03` |
| | **`gauge_k`** | **$k + 1 + k$** | `118.3 ± 1.6` (`114.0 / 297.8`) | **`10.3 ± 0.5`** (`1.09×`) | `1.43e-4 / 1.38e-4` (`0.98×`) | **`1.01`** |
| | `full_inpl` | $k^2 + 1$ | `126.4 ± 14.6` (`105.9 / 2985*`) | `10.8 ± 0.5` (`1.14×`) | `1.45e-4 / 1.47e-4` (`1.01×`) | `1.03` |
| | `each` | $k + k$ | `123.0 ± 1.7` (`118.7 / 247.5`) | `16.0 ± 1.0` (`1.69×`) ↑ | `1.41e-4 / 1.45e-4` (`1.05×`) | `1.06` |
| | `546` | $k + 0$ | `293.2 ± 55.4` (`184.0 / 10170`) | `91.7 ± 17.9` (`9.65×`) ↑ | `1.53e-4 / 1.47e-4` (`0.98×`) | `0.60` |
| **`d=2, c=.9`** (`18.0`) | `full` | $k^2 d^2 + k d^2$ | `198.0 ± 1.8` (`194.3 / 449.2`) | **`20.6 ± 0.5`** (`1.14×`) | `8.03e-4 / 8.03e-4` (`0.99×`) | `1.00` |
| | **`gauge_k`** | **$k d^2 + d^4 + k d^2$** | `232.3 ± 1.6` (`228.9 / 311.7`) | **`21.3 ± 0.5`** (`1.18×`) | `8.33e-4 / 8.38e-4` (`1.01×`) | `1.00` |
| | `full_inpl` | $k^2 d^2 + d^3$ | `237.4 ± 1.6` (`235.7 / 359.6`) | `26.7 ± 0.6` (`1.48×`) | `1.10e-3 / 1.10e-3` (`1.00×`) | `1.00` |
| | `gauge_d3` | $k d^2 + d^4 + d^3$ | `286.5 ± 2.2` (`285.7 / 410.4`) | `28.6 ± 0.6` (`1.59×`) | `1.17e-3 / 1.15e-3` (`0.98×`) | `1.00` |
| | `each` | $k d^2 + k d^2$ | `235.1 ± 1.7` (`230.0 / 315.7`) | `28.0 ± 0.7` (`1.56×`) | `8.30e-4 / 9.05e-4` (`1.10×`) | `1.01` |
| | `each_diag` / `inpl` | $k d^2 + k d$ / $d^3$ | `262.5` / `288.3` | `34.6` (`1.92×`) / `32.2` (`1.79×`) | `0.97×` / `1.08×` | `1.00 / 1.01` |
| | `full_prod` / `546` | — / $k + d^2$ | `246.2` / `335.4` | `30.3` (`1.68×`) / `38.2` (`2.12×`) | `0.99×` / `1.02×` | `1.00 / 0.96` |
| **`d=2, c=.99`** (`18.0`) | `full` | $k^2 d^2 + k d^2$ | `208.6 ± 1.6` (`205.3 / 317.8`) | **`23.4 ± 0.6`** (`1.30×`) | `3.65e-4 / 3.61e-4` (`1.00×`) | `0.98` |
| | **`gauge_k`** | **$k d^2 + d^4 + k d^2$** | `246.2 ± 1.8` (`242.6 / 338.0`) | **`23.1 ± 0.6`** (`1.28×`) | `3.75e-4 / 3.74e-4` (`1.01×`) | `0.98` |
| | `full_inpl` | $k^2 d^2 + d^3$ | `232.1 ± 1.4` (`230.9 / 291.2`) | **`26.7 ± 0.6`** (`1.49×`) | `4.46e-4 / 4.56e-4` (`1.02×`) | `0.99` |
| | **`gauge_d3`** | **$k d^2 + d^4 + d^3$** | `285.2 ± 2.0` (`282.9 / 367.8`) | **`27.9 ± 0.6`** (`1.55×`) | `4.80e-4 / 4.74e-4` (`0.99×`) | `0.98` |
| | `each` | $k d^2 + k d^2$ | `279.1 ± 3.6` (`266.7 / 539.9`) | `53.0 ± 2.3` (`2.94×`) ↑ | `3.76e-4 / 4.13e-4` (`1.07×`) | `0.98` |
| | `each_diag` / `inpl` | $k d^2 + k d$ / $d^3$ | `315.5` / `309.6` | `67.5` (`3.75×`) / `47.2` (`2.62×`) ↑ | `1.02×` / `1.09×` | `0.96 / 1.01` |
| | `full_prod` / `546` | — / $k + d^2$ | `269.8` / `397.2` | `56.0` (`3.11×`) / `96.2` (`5.35×`) ↑ | `0.99×` / `0.98×` | `0.99 / 0.82` |
| **`d=2, c=.999`** (`18.0`) | `full` | $k^2 d^2 + k d^2$ | `207.7 ± 1.7` (`201.6 / 290.6`) | **`27.7 ± 0.9`** (`1.54×`) | `3.08e-4 / 3.05e-4` (`0.96×`) | `0.96` |
| | **`gauge_k`** | **$k d^2 + d^4 + k d^2$** | `232.4 ± 1.9` (`228.0 / 332.3`) | **`26.8 ± 0.9`** (`1.49×`) | `3.15e-4 / 3.14e-4` (`0.98×`) | `0.95` |
| | **`full_inpl`** | **$k^2 d^2 + d^3$** | `216.7 ± 1.4` (`212.0 / 281.3`) | **`26.3 ± 0.7`** (`1.46×`) | `3.24e-4 / 3.39e-4` (`1.03×`) | `0.98` |
| | **`gauge_d3`** | **$k d^2 + d^4 + d^3$** | `253.3 ± 2.3` (`247.0 / 490.4`) | **`27.1 ± 0.7`** (`1.51×`) | `3.44e-4 / 3.53e-4` (`0.98×`) | `0.97` |
| | `each` | $k d^2 + k d^2$ | `255.2 ± 3.3` (`242.7 / 432.2`) | `48.6 ± 2.1` (`2.70×`) ↑ | `3.14e-4 / 3.47e-4` (`1.08×`) | `0.95` |
| | `each_diag` / `inpl` | $k d^2 + k d$ / $d^3$ | `286.5` / `270.2` | `61.9` (`3.44×`) / `41.8` (`2.32×`) ↑ | `1.07×` / `1.09×` | `0.92 / 1.00` |
| | `full_prod` / `546` | — / $k + d^2$ | `232.6` / `359.4` | `44.2` (`2.45×`) / `101.4` (`5.63×`) ↑ | `1.00×` / `0.96×` | `1.02 / 0.63` |
| **`d=4, c=.9`** (`32.0`) | `full` (`QMC`) | $k^2 d^2 + k d^2$ | `335.8 ± 1.7` (`332.7 / 421.7`) | **`51.5 ± 1.0`** (`1.61×`) | `4.53e-3 / 4.13e-3` (`0.92×`) | `1.02` |
| | **`gauge_k`** (`L=64`) | **$k d^2 + d^4 + k d^2$** | `374.2 ± 3.0` (`372.5 / 432.2`) | **`48.5 ± 2.0`** (`1.52×`) | `4.53e-3 / 4.55e-3` (`0.98×`) | `1.02` |
| | `full_inpl` / `gauge_d3` (`L=64`) | $+ d^3$ | `422.5` / `498.6` | `66.1` (`2.07×`) / `72.3` (`2.26×`) | `0.95×` / `0.94×` | `1.02 / 1.02` |
| | `each` (`QMC`) | $k d^2 + k d^2$ | `386.2 ± 2.2` (`383.2 / 529.9`) | `63.6 ± 1.6` (`1.99×`) | `4.66e-3 / 5.12e-3` (`1.11×`) | `1.01` |
| | `each_diag` / `inpl` (`QMC`) | $+ k d$ / $d^3$ | `452.5` / `511.0` | `81.4` (`2.55×`) / `85.7` (`2.68×`) | `0.97×` / `1.10×` | `1.00 / 1.01` |
| | `full_prod` / `546` | — / $k + d^2$ | `463.7` / `532.1` | `90.6` (`2.83×`) / `77.0` (`2.41×`) | `0.95×` / `1.06×` | `1.00 / 0.98` |
| **`d=4, c=.99`** (`32.0`) | `full` | $k^2 d^2 + k d^2$ | `448.8 ± 3.4` (`445.5 / 667.6`) | **`65.1 ± 1.4`** (`2.04×`) | `1.05e-3 / 9.27e-4` (`0.89×`) | `0.94` |
| | **`gauge_k`** (`L=64`) | **$k d^2 + d^4 + k d^2$** | `499.5 ± 5.9` (`495.6 / 647.4`) | **`56.7 ± 2.2`** (`1.77×`) | `1.05e-3 / 1.03e-3` (`0.96×`) | `0.95` |
| | `full_inpl` / `gauge_d3` (`L=64`) | $+ d^3$ | `490.4` / `607.4` | **`67.4`** (`2.11×`) / **`75.2`** (`2.35×`) | `0.97×` / `0.91×` | `0.94 / 0.95` |
| | `each` | $k d^2 + k d^2$ | `586.6 ± 6.7` (`567.1 / 1002`) | `141.3 ± 4.4` (`4.42×`) ↑ | `1.07e-3 / 1.22e-3` (`1.13×`) | `0.91` |
| | `each_diag` / `inpl` | $+ k d$ / $d^3$ | `723.0` / `680.4` | `190.2` (`5.94×`) / `128.8` (`4.02×`) ↑ | `0.98×` / `1.13×` | `0.88 / 0.94` |
| | `full_prod` / `546` | — / $k + d^2$ | `588.0` / `707.4` | `144.4` (`4.51×`) / `154.2` (`4.82×`) ↑ | `0.96×` / `0.97×` | `0.94 / 0.87` |
| **`d=4, c=.999`** (`32.0`) | `full` | $k^2 d^2 + k d^2$ | `474.7 ± 4.2` (`463.4 / 776.8`) | **`95.1 ± 2.5`** (`2.97×`) | `7.78e-4 / 6.71e-4` (`0.84×`) | `0.86` |
| | **`gauge_k`** (`L=64`) | **$k d^2 + d^4 + k d^2$** | `529.2 ± 6.4` (`522.7 / 657.4`) | **`92.1 ± 3.9`** (`2.88×`) | `7.42e-4 / 7.53e-4` (`0.94×`) | `0.84` |
| | **`full_inpl`** / `gauge_d3` (`L=64`) | $+ d^3$ | `493.2` / `595.1` | **`90.2`** (`2.82×`) / `102.9` (`3.22×`) | `0.99×` / `0.91×` | `0.85 / 0.84` |
| | `each` | $k d^2 + k d^2$ | `569.4 ± 6.5` (`552.8 / 955.1`) | `151.5 ± 4.6` (`4.74×`) ↑ | `7.63e-4 / 8.96e-4` (`1.16×`) | `0.84` |
| | `each_diag` / `inpl` | $+ k d$ / $d^3$ | `695.0` / `646.2` | `209.8` (`6.56×`) / `150.5` (`4.70×`) ↑ | `1.08×` / `1.15×` | `0.78 / 0.88` |
| | `full_prod` / `546` | — / $k + d^2$ | `505.7` / `645.5` | `127.6` (`3.99×`) / `174.6` (`5.46×`) ↑ | `1.00×` / `0.98×` | `0.92 / 0.68` |

### 3. Pre-Registered Guesses Scored & Verdict
- **Guess 1 (joint link slashes `546`'s 4–10× down to ~1.2–1.8×):** **CONFIRMED at $d=2$** (`full` `1.14×/1.30×/1.54×` vs `546` `2.12×/5.35×/5.63×`), **PARTIALLY REFUTED at $d=4, c \ge 0.99$** (`full` still `2.04×/2.97×`, `|M|^2/d = 0.86` at `c=0.999` where 16k rows hold only ~4 $g$-epochs/dim, though still 1.8–2.4× below `546`), and **REFUTED on `each` + plane calibration**: (i) `each` rose to `2.94×/2.70×` ($d=2$) and `4.42×/4.74×` ($d=4$), losing most of the link's gain; (ii) neither `546` nor `each` was overconfident on the **plane** (`0.96–1.16×`) — all of their extra `/ln n` came from a locked-in wrong in-plane length/basis.
- **Guess 2 (`each` fewer stuck lives than `full` at $c=0.9$):** **UNDECIDED / NO STUCK LIVES** — `0/200` stuck across every arm and every cell for $d \in \{2, 4\}, c \ge 0.9$.
- **Guess 3 (cutting the $k K^2$ cross):** **STRONGLY CONFIRMED.** Dropping $j \neq \ell$ (`each_diag`, $k d$ cross) breaks $SO(d)$ rotation-gauge links and is the **worst** learner (`3.75×/3.44×` at $d=2$, `5.94×/6.56×` at $d=4$). Dropping all $(k-d)d^2$ **off-plane** cross (keeping ONLY $d^3$ in-plane cross, independent of $k$) preserves the full late gain (`full_inpl`: `1.46×` vs `1.54×` at `d=2 c=.999`; `2.82×` vs `2.97×` at `d=4 c=.999`), costing only an early transient before $\operatorname{col}(M)$ aligns with $U$ (and 1/200 early outlier at $d=1$ `c=.999`).
- **Guess 4 (`gauge_k` fixes 558's wrong-length bug and `each`'s rising `/ln n`):** **STRONGLY CONFIRMED.** Keeping ONE $d^2 \times d^2$ on-plane gauge block plus trace-conserving per-input off-plane $D_i$ ($O(k d^2 + d^4)$) **matches or beats full $O(k^2 d^2)$ covariance on late `/ln n` in ALL 7 cells** (`1.09×` at $d=1$; `1.18×/1.28×/1.49×` at $d=2$; `1.52×/1.77×/2.88×` at $d=4$), cutting `each` in half at `c >= 0.99`. Combining both (`gauge_d3`: $d^3$ cross + $O(k d^2 + d^4)$ cov) gets `1.55×/1.51×` ($d=2$) and `2.35×/3.22×` ($d=4$) with zero $k d^2$ cross and zero $k^2 d^2$ covariance.
- **Chosen items:** `eta_thresh = 0.40` (`0.0` at $d=4, c=0.9$), Sobol seeds `(42, 43)`, 4 damped Gauss-Newton steps, Laplace inflation `1.05` (GH) / `1.15` (QMC), $L \in \{64, 200\}$. Zero learning rates, schedules, or windows.


---

## Section 59 — Prospective Configuration (Song et al. 2024), Stale Evidence, and Miss-Calibrated Precision (562–567)

### 1. Primary-Source Reading of Song et al. (2024) (*Nature Neuroscience*, PMC7615830)
- **What was read:** Full published text and Methods (Eqs. 1–16) from open PMC XML (`PMC7615830`, extracted locally to `/var/tmp/oab/neon/song2024_full.txt`).
- **What could NOT be read:** The separate Supplementary Notes PDF (`41593_2023_1514_MOESM1_ESM.pdf`, containing Suppl. Notes 2.1–2.4 and Suppl. Figs. 1–12) and Algorithm 1 graphic returned HTTP 404 from PMC bin; the paywalled journal page was not accessed.
- **What the paper actually says (verbatim quotes & equations):**
  - *Energy & local dynamics (Methods, Eqs. 2–4, 6, 11–13):* For layered predictive coding networks (PCNs), $E = \sum_l E^l$ with $E^l = \frac{1}{2}(x^l - w^{l-1} f(x^{l-1}))^2$ (Eq. 6) and prediction errors $\varepsilon^l = x^l - w^{l-1} f(x^{l-1})$ (Eq. 11). Clamping input and target, neural activities relax via $\Delta x^l = -\gamma \partial E / \partial x^l = -\gamma \varepsilon^l + f'(x^l) \circ (w^l)^\top \varepsilon^{l+1}$ (Eqs. 3, 12; $\gamma = 0.1$, up to 128 steps, halving $\gamma$ if $E$ rises and stopping after two halvings, typically ~60 iterations), then weights take a point gradient step $\Delta w^l = -\alpha \partial E / \partial w^l|_{x=x^*} = \alpha \varepsilon^{l+1} f(x^l)^\top$ (Eqs. 4, 13).
  - *Interference & online learning (Results, Figs. 1, 3, 4; Methods):* "Prospective configuration reduces interference between different weight modifications while learning a single association" (Discussion), quantified by "target alignment" (cosine between output change after learning and target vector, Fig. 3b–e). In all ML comparisons (FashionMNIST 4-layer 32-hidden sigmoid MLPs, batch size 1, continual learning, concept drift, low data; CIFAR-10 CNNs), "learning rates were optimized independently for each configuration and each model" by grid search; on CIFAR-10 CNNs, "a weight decay of 0.01 and an Adam optimizer were applied for both learning rules" and weights were updated at all 16 inference steps per batch (Methods).
  - *Variational Bayes & target propagation links:* Discussion states: "If the 'energy' in energy-based schemes is variational free energy, prospective configuration can be seen as an implementation of variational Bayes that subsumes inference and learning... dynamic expectation maximization can be regarded as a generalization of predictive coding networks in which the D-step optimizes representations of latent states (analogously to relaxation until convergence during inference) while the E-step optimizes model parameters (analogously to weight modification during learning)." Results link higher target alignment to target propagation (citing unread Suppl. Notes 2.2, 2.4.2).
- **Own inference & disagreement with 562 / user reading:**
  1. **Zero weight uncertainty in Song et al.:** Every spring in Eq. 6 has fixed unit stiffness `1`; there is no weight variance, no precision matrix, and no mechanism that holds back certainty. The variational Bayes / DEM remark infers **point** latent activities $x^*$ and updates **point** weights $w$ with tuned step size $\alpha$ (and Adam on CNNs).
  2. **What settling first really gives vs where it stops short:** Settling computes a within-row cross-layer coordination (approximate Gauss-Newton / target-prop step on one row's energy) that reduces cross-layer interference on that row. It does **not** implement "do not reduce variance until you are certain".
  3. **Disagreement with 562:** Putting per-row activity settling inside a one-pass Gaussian weight belief (`settle_first_v1`, `settle_full_v1`, and our `birth_RS_settle` below) **hurts** in 562's noisy nonlinear world (`full`: `2269` vs `1568`; `diag` `birth_RS_settle`: `2839.5` vs `1711.2` at `r=0.01`, `3298.7` vs `2797.3` at `r=0.1`) because hard settling on one noisy row commits to a local nonlinear peak and stamps its premature Jacobian into precision permanently.

### 2. Exact 1-Row Bayes (Price-Bonnet) & Why No Single-Gaussian ADF Can Undo Stale Precision
- **Dropped term in 562 (`price_bonnet_net_v1.py`, jobs `53460`–`53461`; exact analytical grads asserted `< 1e-7` vs FD; 11-pt 1D GH, $2p = 768$ memory):**
  For $q(\theta) = \mathcal{N}(\mu, P)$ and $\log Z(\mu, P) = \log \mathbb{E}_q[p(y \mid x, \theta)]$, exact moment matching satisfies $\mu_{\text{new}} = \mu + P \nabla_\mu \log Z$ and $P_{\text{new}} = P + P(2\nabla_P \log Z - (\nabla_\mu \log Z)(\nabla_\mu \log Z)^\top)P$. In a linear model, the positive quadratic-miss term $+P J^\top V^{-1} e e^\top V^{-1} J P$ cancels $-(\Delta\mu)(\Delta\mu)^\top$ identically. In a nonlinear net, $\partial V / \partial P > J^\top J$, leaving an uncancelled miss-inflation term $+w^2(\partial V/\partial w - J^2)(e^2 - V)/V^2$ that `settle_first_v1` / `settle_full_v1` dropped.
- **Gaussian Prior Tail Dominance Theorem (Brascamp-Lieb):** Once a single Gaussian $q_t(\theta) = \mathcal{N}(\mu_t, P_t)$ has shrunk so that $P_t^{-1} \succ \sup_\theta \|H_t(\theta)\| \|e_t\| / r$ (with $H_t = \nabla^2 f(\theta, x_t)$ bounded for $\tanh$ with bounded $A$), the exact 1-row log-posterior $-\log[q_t(\theta) p(y_t \mid x_t, \theta)]$ is uniformly strongly convex with curvature $\succeq P_t^{-1} - C_t I$. By Brascamp-Lieb, even **exact** non-linearized 1-row Bayes satisfies $\operatorname{Cov}(\theta \mid y_t) \preceq (P_t^{-1} - C_t I)^{-1}$, so no single-Gaussian assumed-density filter can re-expand $P_t$ once stale rows shrink it.
- **Empirical confirmation (`53460` `r=0.01`, `53461` `r=0.1`, 20 lives, 13,500 rows):** Keeping the exact Price-Bonnet term cuts `settle_first_v1` by ~400 pts and calibrates early (`t/c = 0.99x` at 500 rows, `r=0.1`), but because bilinear inflation scales as $w_1 w_2 \to 0$, it still ends falsely sure: `r=0.01` `pbp_full 2862.3` (`419x`), `pbp_mean 2347.9` (`0.17x` from variance spikes, `hi=40038`) vs `settle_v1 2744.9` (`341x`); `r=0.1` `pbp_full 2800.4` (`31.3x`), `pbp_mean 2835.2` (`31.8x`) vs `settle_v1 3240.5` (`41.6x`).

### 3. Refutation of Movement-Only Staleness (563) — The Movement Lock (`stale_evidence_v1.py`)
- **Setup (jobs `53493`–`53496`, 15×5 2D GH verified `< 3%` vs 50k MC):** Implemented both single-step 563 (`step_R`) and cumulative precision-weighted birthplace $M - \bar M$ (`birth_R`, `birth_RS`, `birth_RS_settle`, memory $3p + 2o$, zero double-counting via effective noise $\bar r$) on 562's `20-16-4` net (20 lives `diag`, 5 lives `full` 384×384).
- **Why movement-only 563 locks:** The true linearization remainder of past rows linearized at $\bar\theta$ is $R(\theta^*, \bar\theta; x)$, which depends on the **unknown distance** $\theta^* - \bar\theta$, NOT the past movement $M_t - \bar\theta$. Once $P_t$ shrinks prematurely (at `r=0.1`, or late at `r=0.01`), $\Delta M = P_t g \to 0 \implies M_t - \bar\theta \to 0 \implies \tau^2(M_t - \bar\theta) \to 0$: positive-feedback **movement lock** leaves `rb/r -> 1.01` even while `t/c = 16x–137x`.
- **Results (`13,500` rows):**
  - `diag r=0.01` (`53493`): `birth_RS 1711.2 ± 58.7` (`t/c 137.4x`, `rb/r 1.18/1.11`, beats Adam `1916`), `step_R 1836.9` (`106x`), `birth_R 1938.2` (`130x`), `none 2219.8`, `birth_RS_settle 2839.5` (settling hurts by `+1128`!).
  - `diag r=0.1` (`53494`): `birth_RS 2797.3 ± 102.1` (`t/c 30.8x`, `rb/r 1.00/1.01`, loses to Adam `2756`), `birth_RS_settle 3298.7`.
  - `full r=0.01` (`53495`, 5 lives): `full_ekf 1316.3 ± 111.0` (late `0.0664`, `131.2x`), `full_birth_R 1065.0 ± 75.5` (`0.0487`, `89.3x`), `full_birth_RS 960.8 ± 42.3` (`0.0428`, `79.2x`, `rb/r 1.03`).
  - `full r=0.1` (`53496`, 5 lives): `full_ekf 1568.0 ± 62.5` (`0.0795`, `16.4x`), `full_birth_R 1562.1 ± 67.2` (`0.0794`, `16.2x`), `full_birth_RS 1557.0 ± 61.4` (`0.0790`, `16.2x`, `rb/r 1.01`) — completely locked.

### 4. Predictive-Likelihood Miss Calibration (`miss_cal_net_v1.py`, `miss_cal_net_v2.py` — Item 567)
- **Derivation & exact theorems (all identities asserted `< 1e-7` vs FD):**
  Split precision into exact prior $\Lambda_0$ (never stale) plus past data $\Lambda_{\text{past}}$: $\Lambda(z) = \Lambda_0 + e^{-z}\Lambda_{\text{past}}$. At $z=0$, $\partial P/\partial z = P \Lambda_{\text{past}} P = P - P \Lambda_0 P \succeq 0$ (full-matrix $D_t = S_t - (P J^\top)^\top \Lambda_0 (P J^\top)$ costs $O(D o^2)$ extra). For $\ell_t(z) = \log p(y_t \mid x_t, \Lambda(z))$, exact score and Fisher info are $g_z(t) = \alpha_t^\top \dot\mu_y + \frac{1}{2}(\alpha_t^\top D_t \alpha_t - \operatorname{tr}(V_t^{-1} D_t))$ and $I_z(t) = \dot\mu_y^\top V_t^{-1} \dot\mu_y + \frac{1}{2}\operatorname{tr}((V_t^{-1} D_t)^2)$, with $\mathbb{E}[g_z(t)] = 0$ iff claimed covariance equals true residual covariance. Update: $\Delta z_t = g_z(t)/(H + I_z(t))$ (pre-update $e_t$, zero leakage), $\Lambda_{\text{past}} \leftarrow e^{-\Delta z_t}\Lambda_{\text{past}} + \Delta\Lambda_t$ (memory $2p = 768 < 3p$ Adam).
  - *Exact linear-world sum:* In any calibrated $p$-parameter linear model over $T \to \infty$, $\sum_{t=1}^\infty \operatorname{KL}_t(1 \| \beta) = \frac{p}{2}(\frac{1}{\beta} - 1 + \ln \beta)$ and $\sum_{t=1}^\infty I_z(t) = \frac{p}{2}$ (independent of $r, o, T$). At finite $t$, effective dof is $\gamma_t = \operatorname{tr}(I_p - \Lambda_0 P_t)$.
  - *Exact OU variance & inflow-outflow lag theorems for any constant curvature $H$:*
    (1) Calibrated linear-world stationary variance $\operatorname{Var}(z_t) = \frac{1}{2H - I_z(t)} \approx \frac{1}{2H}$ (independent of $p, r, o, T$).
    (2) Stale nonlinear-world balance (inflow $c_t/(pr) = \text{outflow } \mathbb{E}[\Delta z_t]$) gives equilibrium lag $t_{\text{true}} - c_t = \frac{2 o r}{p} H$. Thus $H = \gamma/2 \approx p/2$ lags by $o r$ (`0.04` at `r=0.01`, `0.40` at `r=0.1`), explaining `v1`'s `t/c = 6.3x / 14.1x`; $H = 1$ drops the lag by $p/2 = 192\times$ at the cost of $\operatorname{Var}(z) \approx 1/2$ (Jensen factor $e^{1/4} \approx 1.28 \Rightarrow t/c \approx 0.78\times$); $H = \sqrt{\gamma/2}$ balances both ($\operatorname{Var}(z) \approx 0.036$, lag $0.29 r$).
- **CHOSEN ITEMS (explicitly marked; line stopped here per Lead `ffeda80f`):**
  - **`H` is a dial:** $H = \gamma/2$ is the honest information about one constant scale (and stays `6x–14x` falsely sure); $H = 1$ and $H = \sqrt{\gamma/2}$ assert how fast the scale may change and were picked from a menu after observing `v1`.
  - 1-step $\Delta z_t$ was clipped at `±3` (1D modes at `±6`); `exp1_exact1d` used $\beta \sim \operatorname{Exp}(1)$.

#### Benchmark Tables (`13,500` rows, `seed=1`; `diag` & linear = 20 lives, `full` = 5 lives)

| Benchmark / Method (memory) | `r=0.01` Summed (max) | `r=0.01` Late true / claim (`t/c`) | `r=0.1` Summed (max) | `r=0.1` Late true / claim (`t/c`) | Jobs |
|---|---:|---:|---:|---:|---|
| **Linear Control `p=384`** (`k=96,o=4`) | | | | | `53526–53527` |
| `exact_diag` ($2p$) | `614.4 ± 8.7` | `0.00053 / 0.00052` (`1.01x`) | `895.9 ± 10.9` | `0.00515 / 0.00506` (`1.02x`) | |
| `gamma_half` ($H=\gamma/2$, $2p$) | `611.4 ± 8.5` | `0.00053 / 0.00053` (`0.99x`) | `873.7 ± 9.7` | `0.00508 / 0.00513` (`0.99x`) | |
| `sqrt_gamma` ($H=\sqrt{\gamma/2}$, $2p$) | `612.4 ± 8.5` | `0.00053 / 0.00053` (`1.01x`) | `870.3 ± 9.4` | `0.00515 / 0.00510` (`1.01x`) | |
| `unit_1step` ($H=1$, $2p$) | `619.9 ± 8.6` | `0.00077 / 0.00054` (`1.42x`) | `924.6 ± 11.0` | `0.00746 / 0.00527` (`1.42x`) | |
| `exp1_1d` (Gumbel skewed, $2p$) | `686.2 ± 8.4` | `0.00670 / 0.01306` (`0.51x`) | `1535.1 ± 11.1` | `0.06120 / 0.11727` (`0.52x`) | |
| **Nonlinear `diag` `20-16-4`** (20 lives) | | | | | `53503–53504`, `53528–53529` |
| Best tuned Adam ($3p$, 562) | `1916` | `0.068` / — | `2756` | `0.136` / — | 562 |
| `settle_first_v1` ($2p$, 562) | `2744.9` | `0.151 / 0.00044` (`341x`) | `3240.5` | `0.193 / 0.0046` (`41.6x`) | `53460–53461` |
| `birth_RS` (563, $3p+2o$) | `1711.2 ± 58.7` (`2364`) | `0.0930 / 0.00068` (`137.4x`) | `2797.3 ± 102.1` (`3760`) | `0.1778 / 0.00577` (`30.8x`) | `53493–53494` |
| `gamma_half` ($H=\gamma/2$, $2p$) | `1095.7 ± 35.3` (`1435`) | `0.03395 / 0.00541` (`6.28x`) | `2462.4 ± 66.6` (`2946`) | `0.14353 / 0.01018` (`14.10x`) | `53503–53504` |
| `birth_RS_score` ($H=\gamma_k/2$, $3p+2o$) | `1111.2` (`score_layer`) | `0.02915 / 0.00429` (`6.79x`) | `2433.2 ± 65.8` (`2926`) | `0.14055 / 0.01029` (`13.66x`) | `53503–53504` |
| **`sqrt_gamma` ($H=\sqrt{\gamma/2}$, $2p$)** | **`1101.8 ± 40.0` (`1518`)** | **`0.03098 / 0.03027` (`1.02x`)** | **`1892.8 ± 53.3` (`2292`)** | **`0.08156 / 0.06177` (`1.32x`)** | `53528–53529` |
| `unit_exact1d` ($H=1$, $2p$) | `1204.6 ± 48.8` (`1661`) | `0.03643 / 0.04193` (`0.87x`) | `2207.1 ± 52.3` (`2545`) | `0.10747 / 0.13206` (`0.81x`) | `53528–53529` |
| `unit_1step` ($H=1$, $2p$) | `1254.9 ± 44.0` (`1888`) | `0.03878 / 0.05294` (`0.73x`) | `2215.5 ± 59.1` (`2779`) | `0.10707 / 0.12823` (`0.84x`) | `53528–53529` |
| `ekf_unit` (1-fwd no GH, $2p$) | `1393.5 ± 71.7` (`2474`) | `0.03849 / 0.04430` (`0.87x`) | `2304.1 ± 96.5` (`3492`) | `0.10541 / 0.08154` (`1.29x`) | `53528–53529` |
| **Nonlinear `full` `384×384`** (5 lives) | | | | | `53495–53496`, `53505–53506`, `53530–53531` |
| `reread_v1` ceiling (stores all rows, 565) | — | `0.00028` (`~1.0x`) | — | `0.0029` (`~1.0x`) | 565 |
| `full_ekf` | `1316.3 ± 111.0` | `0.06640 / 0.00051` (`131.2x`) | `1568.0 ± 62.5` | `0.07953 / 0.00485` (`16.40x`) | `53495–53496` |
| `full_birth_RS` (563) | `960.8 ± 42.3` | `0.04282 / 0.00054` (`79.2x`) | `1557.0 ± 61.4` | `0.07903 / 0.00487` (`16.24x`) | `53495–53496` |
| `full_score_g` ($H=\gamma/2$) | `558.2 ± 67.4` | `0.01088 / 0.00107` (`10.14x`) | `1368.5 ± 42.2` | `0.06259 / 0.00632` (`9.90x`) | `53505–53506` |
| **`full_sqrt` ($H=\sqrt{\gamma/2}$)** | **`611.0 ± 58.9`** | **`0.00483 / 0.00284` (`1.70x`)** | **`1077.7 ± 37.7`** | **`0.03473 / 0.01534` (`2.26x`)** | `53530–53531` |
| `full_unit` ($H=1$) | `1019.7 ± 106.0` | `0.01352 / 0.01359` (`0.99x`) | `1220.7 ± 88.6` | `0.03469 / 0.02185` (`1.59x`) | `53530–53531` |

- **Pre-registered guesses scored:**
  - `stale_evidence_v1`: Guess 1 (`step_R` fails `>20x`) **CONFIRMED** (`106x/30x`); Guesses 2–3 (`birth_RS` fixes `t/c` to `1–4x` and slashes `full` late miss by 5–30×) **REFUTED** (`137x/31x` diag, `79x/16x` full — movement lock).
  - `miss_cal_net_v1`: Guess 1 (linear control `t/c 0.85–1.25x` within 5%) **CONFIRMED** (`0.99x`, beats `exact_diag`); Guesses 2–3 (`gamma/2` beats Adam on both `r`) **CONFIRMED on sum** (`1096 < 1916`, `2462 < 2756`), **REFUTED on `t/c`** (`6.3x / 14.1x` diag, `10.1x / 9.9x` full — caused by exact lag $o r$).
  - `miss_cal_net_v2`: Guess 1 (linear `sqrt_gamma 0.90–1.15x`, `unit_1step` wider spread, `exp1_1d` skewed) **CONFIRMED** (`1.01x [0.87,1.24]`, `1.42x [0.85,4.66]`, `0.51x`); Guess 2 (`diag r=0.01` `t/c 0.8–2.0x` and `sum 700–1050`; `r=0.1` `t/c 0.8–2.5x` and `sum 1700–2300`) **CONFIRMED on `r=0.1`** (`1893`, `1.32x`) and **`t/c` on `r=0.01`** (`1.02x`), **barely missed `sum <= 1050` on `r=0.01`** (`1102`); Guess 3 (`full_sqrt` `r=0.01 < 0.005`, `t/c 0.8–2.0x`) **CONFIRMED at `r=0.01`** (`0.00483`, `1.70x`) and **missed at `r=0.1`** (`0.0347`, `2.26x`, still `12x` above `reread_v1`'s `0.0029`).
- **Verdict:** Unearned certainty was the primary failure of one-pass Gaussian learning (`sqrt_gamma` with $2p$ memory beats best tuned Adam on every single life at both `r=0.01` and `r=0.1` with `t/c = 1.02x / 1.32x`), but `H` is an installed dial and even full 384×384 remains `12x–17x` above `reread_v1`'s `0.00028 / 0.0029`. Line closed here; moving to emergent fixed-size memory design.

---

## Section 60 — Deterministic Misspecified Learning ($r = 0$), Shared-Miss Certainty, and Audit of Item 570 (`129182fb`)

### 1. Theory & Formal Lean 4 Proofs (`SharedMissCertainty.lean` — verified clean via `check.sh`)
Drop noise $r$ altogether: $y_t = f^*(x_t) = f_{\theta^*}(x_t) + b(x_t)$ with zero chance ($r = 0$), deterministic law residual $b \not\equiv 0$, population best-in-class $\theta^* = \arg\min_\theta \mathbb{E}_\mu[\|f^*(x) - f_\theta(x)\|^2]$ ($\mathbb{E}_\mu[J^\top b] = 0$), bread $A = \mathbb{E}[J^\top J]$, and meat $B = \mathbb{E}[J^\top b b^\top J]$.

- **(a) What a row tells us about the weights when its miss is shared with similar rows:**
  For a linear write $\theta_t = \theta_{t-1} + g_t e_t$ ($e_t = -\phi_t^\top \delta_{t-1} + b_t$, $\Sigma_{t-1} = \mathbb{E}[\delta_{t-1}\delta_{t-1}^\top]$, $\sigma_b^2 = \mathbb{E}[b_t^2]$) with cross-covariance $c_t = \mathbb{E}[\delta_{t-1} b_t]$ (how much earlier writes already absorbed the shared miss $b_t$):
  1. *Exact optimal 1-step write (`optimal_shared_miss_gain`, `postVar_ge_opt` in Lean for 1D scalar $p = 1$; matrix generalization below by hand):*
     $$g_t^* = \frac{\Sigma_{t-1}\phi_t - c_t}{\phi_t^\top \Sigma_{t-1}\phi_t - 2\phi_t^\top c_t + \sigma_b^2}, \qquad \Sigma_t^* = \Sigma_{t-1} - \frac{(\Sigma_{t-1}\phi_t - c_t)(\Sigma_{t-1}\phi_t - c_t)^\top}{\phi_t^\top \Sigma_{t-1}\phi_t - 2\phi_t^\top c_t + \sigma_b^2}.$$
  2. *Exact repeat ($\phi_2 = \phi_1$, $\rho = 1$) gives zero weight information (`repeat_row_zero_info` in Lean, 1D):* After seeing a row once ($c = 0$), $\Sigma_1\phi = \frac{\sigma_b^2}{\phi^\top \Sigma_0\phi + \sigma_b^2}\Sigma_0\phi = c_2$, so $\Sigma_1\phi - c_2 = 0 \implies g_2^* = 0$ and $\Sigma_2^* = \Sigma_1$. A repeat teaches nothing about $f^*(x)$ (only the frequency $\mu(x)$ if $\mu$ is unknown). For a same-feature row ($\phi_2 = \phi_1$) with residual correlation $\rho \in [0, 1]$, `similar_row_innovation` in Lean proves only that the 1-step innovation numerator shrinks by $(1 - \rho)$; **red-team correction:** the denominator also shrinks with $\rho$, so exact 2-row Bayes precision gain (matching `clusterPrec` at $m=2$) is $\Delta\Lambda_2 = \frac{1-\rho}{1+\rho}\frac{\phi^2}{v}$ (linear in $1-\rho$ near $\rho=1$, not $(1-\rho)^2$). Moreover, if $\phi_2 \neq \phi_1$ (distinct similar inputs), differencing $y_2 - y_1 = (\phi_2 - \phi_1)^\top \theta^* + (b_2 - b_1)$ *cancels* shared $b$ as $\rho \to 1$, yielding noiseless information on $(\phi_2 - \phi_1)^\top\theta^*$ and breaking the identical-$\phi$ ceiling.
  3. *General GP residual $b \sim \mathcal{GP}(0, K)$, $r = 0$:* Row $t$ adds only $\Delta\Lambda_t = \tilde\phi_t \tilde\phi_t^\top / \sigma_t^2$ from the conditional innovation orthogonal to past similar rows ($\tilde\phi_t = \phi_t - \Phi_{<t}^\top K_{<t}^{-1} k_t$, $\sigma_t^2 = K(x_t,x_t) - k_t^\top K_{<t}^{-1} k_t$). Computing $c_t$ or $K_{<t}^{-1} k_t$ requires $O(n)$ stored past rows and is impossible in $O(p)$ fixed memory.

- **(b) Does certainty grow slower than the count $n$, and at what rate (as a consequence, not a part)?**
  Two distinct targets must be separated:
  1. *Bayesian precision of latent $\theta$ under $y = \theta^\top\phi(x) + b(x)$, $b \sim \mathcal{GP}(0, K)$, $r = 0$:*
     - In a similarity neighborhood visited $m$ times with pairwise residual correlation $\rho \in (0, 1]$ (`cluster_precision_ceiling`, `cluster_precision_strict_lt`, `cluster_precision_limits` in Lean): $\Lambda(m) = \frac{1}{\sigma_b^2}\frac{m}{1 + (m-1)\rho} \le \frac{1}{\sigma_b^2 \rho}$ — **saturates at $1/\rho$ effective rows ($O(1)$, rate $n^0$)** rather than $m$ (at $\rho = 0$ recovers $m/\sigma_b^2$; at $\rho = 1$ freezes at $1/\sigma_b^2$).
     - On continuous $\mathbb{R}^d$, $\Lambda_n = \Lambda_0 + \Phi^\top K_n^{-1}\Phi \preceq \Lambda_0 + G_{\mathcal{H}_K} = O(1)$ whenever $\phi \in \mathcal{H}_K$ (smooth `tanh` net fitting rougher piecewise-smooth MuJoCo contact dynamics: certainty saturates at $O(1)$ because $\theta^\top\phi$ and $b$ are non-identifiable). If $\phi \notin \mathcal{H}_K$ ($s_\phi < s_b$), $\Lambda_n$ grows at fractional power $n^{\min(1, 2(s_b - s_\phi)/d)}$ (or $\log n$ at $s_\phi = s_b$).
  2. *Frequentist precision of the population projection $\theta^* = A^{-1}\mathbb{E}_\mu[\phi f^*]$ under whole-life squared miss:*
     - On **i.i.d.** inputs from stationary $\mu = \mu_{\text{fut}}$, $g_t = J(x_t)^\top b(x_t)$ are i.i.d., so $\operatorname{Cov}(\hat\theta_n - \theta^*) = \frac{1}{n} A^{-1} B A^{-1}$: **certainty still grows linearly as $n$**, rescaled by White's sandwich $A^{-1} B A^{-1}$ instead of $r A^{-1}$ (consistent with 569's i.i.d. `1000->3000->10000` excess dropping ~3× per 3× rows with a 10–30× larger constant!).
     - Certainty about $\theta^*_{\text{fut}}$ grows strictly slower than $n$ when visits are autocorrelated ($n_{\text{eff}} = n / (1 + 2\sum (1-k/n)\rho_k) \sim n^\alpha$ for $\rho_k \sim k^{-\alpha}$) or saturates at **$O(1)$** under distribution shift $\mu_{\text{fut}} \neq \mu_{\text{past}}$ (`shift_excess_exact` in Lean: $4(p-q)^2 b^2 > 0$ permanent excess because $b \neq 0$ shifts $\theta^*$).

- **(c) Fixed-memory $r$-free writes & exact cases where they lose to tuned Adam:**
  - *Exact $r$-free 1-row projection (Polyak step $\Delta\theta = \frac{\frac{1}{2}\|e\|^2}{\|g\|^2} g$, $1p$ memory; Block-Kaczmarz $J^\top(JJ^\top)^{-1} e$, $1p$ memory):* Zero $r$, zero rate, zero extra state. **Exact loss to Adam (1D stationary excess $\frac{\alpha}{2-\alpha} v$ by hand; monotonicity lemma `kaczmarz_misspec_floor` in Lean):** in 1D under irreducible miss $v = \mathbb{E}[b^2]$, stationary excess miss is $\frac{\alpha}{2-\alpha} v$ ($v$ for Kaczmarz $\alpha=1$, $v/3$ for Polyak $\alpha=1/2$), strictly worse than a tuned small-rate $\eta < \alpha$ whenever $v$ is large (note: on multi-output $o=18$ `random`, empirical excess is $2.2\times$ floor rather than $1.33\times$).
  - *Exact $r$-free unweighted online Gauss-Newton (`ogn_diag`, $2p$ memory, $1/t$ curvature):* In `53572`, `ogn_diag` used prior ridge `2/v_l` with unweighted `J'J` (implicitly $r = 1.0$, $100\text{–}250\times$ too large) and never decayed stale early-basin $J^\top J$, locking weights early (`.068` lived, `.130` random).

### 2. Audit of Item 570 & One-Minute GPU Run on Saved Lived Rows (`lived_misspec_v1.py`, job `53572`)
- **Part 1 — Attack on item 570 (lives `n0`, `n1`, `h=64` and `n0`, `h=128`; `60` LM steps vs `200` LM steps):**

| Life / width / LM budget | `train` | `inDist` (`ep 0..59`) | `fut` (`ep 60..69`) | `fut all` (`d=1.13–1.15`): `raw570` / `sign` / `rowUnit` / `e2` / `noHub` | `inDist all` (`d=1.13`): `raw` / `sign` / `rowUnit` |
|---|---:|---:|---:|---|---|
| `n0 h=64` 60-LM | `.00469` | `.00525` | `.00876` | `.374` / `.328` / **`.455`** / `.363` / `.397` | `.202` / `.235` / `.318` |
| `n0 h=64` 200-LM | `.00408` (`-13%`) | `.00463` (`-12%`) | `.00776` (`-11%`) | `.387` / `.348` / **`.459`** / `.347` / `.408` | — |
| `n1 h=64` 60-LM | `.00563` | `.00624` | `.00963` | `.423` / `.373` / **`.483`** / `.393` / `.435` | `.271` / `.259` / `.347` |
| `n1 h=64` 200-LM | `.00322` (`-43%`) | `.00376` (`-40%`) | `.00689` (`-28%`) | `.376` / `.325` / **`.421`** / `.329` / `.387` | — |
| `n0 h=128` 60-LM | `.00384` | `.00441` | `.00723` | `.349` / `.307` / **`.408`** / `.314` / `.346` | `.159` / `.202` / `.265` |
| `n0 h=128` 200-LM | `.00265` (`-31%`) | `.00331` (`-25%`) | `.00558` (`-23%`) | `.295` / `.278` / **`.365`** / `.276` / `.310` | — |

  - **Verdict on 570:** (1) **NOT uneven spread:** sign-only (`.278–.348`) and row-unit-normalized correlations (`.365–.459`, higher than raw!) are immune to per-row spread; heteroscedasticity (`e2 = .276–.393`) coexists and slightly dilutes raw Pearson corr, while hubness and centering change nothing. (2) **Unfinished fitting IS real:** 60 LM steps stopped early (`-13%` to `-43%` train miss, `-11%` to `-28%` future miss when run to 200 LM), yet similarity corr stays `.295–.387` (`rowUnit .365–.459`) after 200 LM. (3) **Distribution shift (`ep 0..59 -> 60..69`) inflates 570's number:** `fut` miss is `1.7–1.8×` larger than `inDist`, and `fut` all-corr (`.349–.423`) is much higher than `inDist` all-corr (`.159–.271`) at identical neighbor distance `d=1.13`.

- **Part 2 — $r$-free online writes on `lived_adam_v1.py` bar (60k lived rows, `h=64`, `p=2706`, 31.5s GPU; Adam bar `.0198, .0154, .0196, .0678`; reread-all `.007–.023`):**

| World | Tuned Adam (`3p`, best of 5) | **`polyak` (`1p`, 0 dials)** | `kaczmarz` (`1p`, $\alpha=1$) | `ogn_diag` (`2p`, $1/t$) | `polyak_avg` (`2p`) |
|---|---:|---:|---:|---:|---:|
| `lived 0` | `.0198` | **`.0238`** | `.0727` | `.0679` | `.1690` |
| `lived 1` | `.0154` | **`.0161`** | `.0429` | `.0512` | `.1565` |
| `lived 2` | `.0196` | **`.0207`** | `.0612` | `.0631` | `.1734` |
| `lived 3` | `.0678` | `.1352` | `.2929` | `.0805` | `.1378` |
| `random 0–3` (`.004` floor) | — | **`.0086–.0091`** | `.0206–.0497` | `.1291–.1302` | `.0333–.0347` |

- **Pre-registered guesses scored:** All Part 1 guesses **CONFIRMED** (`sign`/`rowUnit` strongly positive, `e2` positive, `200-LM` cuts miss `11–43%` while keeping corr `~0.30–0.39`); only `inDist` all-corr (`.159–.271`) was lower than guessed (`0.35–0.55`), exposing the `ep 0..59 -> 60..69` shift inflation. All Part 2 guesses **CONFIRMED** (`polyak` `.0161–.0238` on lives 0–2, `.1352` on life 3 matching Part (c) bounce floor; `kaczmarz` and `ogn_diag` ~3× worse on lives 0–2; `polyak_avg` degraded by nonlinear basin averaging, even on `random`).

---

## Section 61 — One-Pass $O(p)$ Memory Lower Bounds & Derived Proximal Linearized AdaGrad (`376adade`)

### 1. Proofs First (Lean 4 in `OnePassLowerAndProx.lean` — verified clean via `check.sh`; red-team scope tightenings applied; hand parts marked explicitly)

- **Why `polyak`'s `1/2` was a fixed choice (Lean `polyak_half_is_loose_bound`, noiseless 1D):**
  For 1D noiseless ($b=0$) exact quadratic miss $\ell(\theta) = \frac{1}{2}(y - \theta\phi)^2$ with $y = \theta^*\phi$, exact quadratic identity gives $g(\theta^* - \theta) = 2\ell$, so the full-repair minimizer is $\eta^* = 2\ell/g^2 = 1/\phi^2$ (0 error), whereas Polyak's $\ell/g^2 = 1/(2\phi^2)$ leaves $\frac{1}{4}(\theta-\theta^*)^2$. Under misspecification $b \neq 0$, the `1/2` acts as an ad-hoc miss-variance damper (which is why $\alpha = 1$ Kaczmarz bounces ~3× worse empirically).
- **Scoped lower bounds on unstructured / diagonal one-pass $O(p)$ memory (and exact bypasses found by red-team!):**
  1. *Unaveraged scalar $1/t$ anisotropy wall (Lean `diag_anisotropy_lower_bound`, tightened after red-team; SGD variance formula by hand):* On a 2D coupled linear model with fast/slow eigenvalues $\lambda_+ > \lambda_- > 0$ ($\kappa = \lambda_+/\lambda_-$) and miss variance $v > 0$, any unaveraged scalar step $\eta_t = \gamma/t$ achieving $O(1/t)$ squared bias decay ($\gamma\lambda_- > 1/2$) pays asymptotic fast-mode excess variance $\frac{\gamma^2\lambda_+^2 v}{2\gamma\lambda_+ - 1} > \frac{\kappa}{4} v$ (against $O(p^2)$ OLS's $v$). **Scope / bypass:** applies only to unaveraged $\gamma/t$ SGD; tail-averaged / accelerated SGD ($2p\text{–}3p$) attains $1\cdot v/n$ asymptotic variance!
  2. *Unaccelerated first-order slow-mode bias wall (Lean `polyak_ruppert_slow_mode_bias` + Bernoulli induction & averaging factor by hand):* With unaccelerated constant step $\eta \in [0, 1/\lambda_+]$, every $t < n$ satisfies $(1 - \eta\lambda_-)^t \ge 1 - n\eta\lambda_- \ge 1 - n/\kappa$, so for all $n \le \kappa/2$, slow-mode squared predictive bias stays $\ge \frac{1}{4}\lambda_- d_0^2$. **Scope / bypass:** accelerated/momentum tail-averaged SGD ($3p$, Jain et al. COLT 2018) contracts in $\tilde O(\sqrt{\kappa})$ instead of $O(\kappa)$; also `53572`'s `polyak_avg` averaged from $t=1$ rather than tail-averaging.
  3. *Diagonal quadratic-cancellation impossibility (Lean `diag_le_rank1_zero`):* For any coupled rank-1 row $(\phi_1, \phi_2)$ with $\phi_1, \phi_2 \neq 0$, the ONLY nonnegative diagonal matrix $\operatorname{diag}(d_1, d_2) \preceq \phi\phi^\top$ is $0$. Thus no diagonal $O(p)$ metric $M_{t+1} - M_t$ can cancel $-\frac{1}{2}\|J_t(\theta_t - \theta^*)\|^2$ per row like $O(p^2)$ Vovk/RLS.
  4. *Unstructured $c p$-memory Grassmannian wall (by hand) & SSV19 scope:* Preconditioning an **unstructured** $r_{\text{ask}}$-dimensional subspace of $\mathbb{R}^p$ ($r_{\text{ask}} = 69\text{–}361$ of $p = 2,706$ in 569) takes $r_{\text{ask}}(p - r_{\text{ask}}) = \Theta(r_{\text{ask}} p)$ floats. (Red-team correction: Sharan-Sidford-Valiant STOC 2019 prove $\Omega(p\log\log(1/\epsilon))$ — not $\log(1/\epsilon)$ — for isotropic tiny-noise regression, inapplicable here.) **MAJOR BYPASS (tested in §62):** A 2-layer MLP is NOT an unstructured vector in $\mathbb{R}^p$; its Gauss-Newton blocks have Kronecker structure fitting inside Adam's $3p$ budget on balanced widths!
- **ONE derived diagonal $2p$ rule from whole-life squared miss ($r = 0$, no `1/2`, no installed split/doubt/spread/similarity module):**
  1. *AdaGrad constant (Lean `adagrad_sqrt_sum_step`, `adagrad_opt_constant`, `adagrad_opt_constant_min`):* Minimizing the 1D telescoping bound $\frac{1}{2}(D^2/c + 2c)\sqrt{\sum_{t=1}^T g_{t,i}^2}$ yields $c_\ell^* = D_\ell/\sqrt{2} = \sqrt{\frac{3}{4} v_\ell}$ from the benchmark init scale $D_\ell = \sqrt{\frac{3}{2} v_\ell}$ ($v_1 = 1.5^2/24, v_2 = 1/64$). **Honest caveats (red-team):** (i) exact telescoping requires bounded iterates $\max_{t < T} |\theta_t - \theta^*| \le D$ (no projection in code), (ii) on `lived`, $v_1, v_2$ are the benchmark init scales (not a true HalfCheetah prior), and on `random`, `f/f.std(0)` rescales true $V^*$ by $\approx 1.3\times$ (also `lived_adam_v1.py`'s inherited harness normalizes `X, Y` using `[:60000]` on `lived` and `70k` on `random`, kept unchanged only for apples-to-apples comparison).
  2. *Linearized proximal squared-miss update (Lean `prox_regret_identity`, `prox_tighter_than_explicit` — 1D linearized, non-strict `<=` with strict `<` when $j e \neq 0$; matrix Woodbury by hand, asserted `< 1e-10` vs full $p \times p$ solve):*
     $$\theta_t = \arg\min_\theta\left\{\frac{1}{2}\|\theta - \theta_{t-1}\|_{W_t^{-1}}^2 + \frac{1}{2}\|e_t - J_t(\theta - \theta_{t-1})\|^2\right\} \implies \Delta\theta_t = W_t J_t^\top(I_o + J_t W_t J_t^\top)^{-1} e_t,$$
     with $W_{t,ii} = c_\ell^*/\sqrt{\sum_{s=1}^t g_{s,i}^2}$ ($2p$ memory $<$ Adam's $3p$). Strictly dimensionless ($[J W J^\top] = 1$), tighter than explicit AdaGrad on the linearized objective, and prevents row-1 overshoot without clipping. (On the nonconvex `tanh` net, linearized regret does not bound true nonconvex regret.)
  3. *Scaling analysis (by hand):* Because convex AdaGrad decays as $1/\sqrt{t}$ instead of $1/t$, late $J_t W_t J_t^\top$ stays $O(1)$ at $t = 60,000$, keeping late single-row residual repair high and causing occasional outlier-row variance spikes on high-miss lives. (Note: `lived_prox_adagrad_v1.py` logged residual repair $1 - \|(I+S)^{-1}e\|^2/\|e\|^2$ rather than the docstring's $\operatorname{tr}(S(I+S)^{-1})/o$; fixed in §62 to log both explicitly.)

### 2. Single Derived Run on Saved Lived & Random Lives (`lived_prox_adagrad_v1.py`, job `53644`, 21s GPU)
- **Exact same protocol as `lived_adam_v1.py` (`60,000` rows in lived order, `h=64, p=2,706`, 5-look mean `56k..60k` on `ep 60..69`, plus single `60k` mark and measured emergent diagnostics):**

| World | Best-of-5 Adam (`3p`) | `polyak` (`1p`, `53572`) | **`prox_adagrad` (`2p`, 5-look `56k..60k`)** | `prox_adagrad` (`60k` alone) | Measured `repair_frac` (`1k -> 60k`) | Late `wW` / `wV` (`60k`) |
|---|---:|---:|---:|---:|---:|---:|
| `lived 0` | `.0198` | `.0238` | **`.0224`** | **`.0191`** | `.878 -> .648` | `.0235 / .0071` |
| `lived 1` | `.0154` | `.0161` | **`.0161`** | **`.0143`** | `.883 -> .665` | `.0251 / .0076` |
| `lived 2` | `.0196` | `.0207` | **`.0202`** | **`.0180`** | `.883 -> .651` | `.0222 / .0072` |
| `lived 3` | `.0678` | `.1352` | **`.1166`** | **`.0504`** | `.869 -> .596` | **`.0142 / .0047`** |
| `random 0` | `.0119` | `.0091` | **`.0090`** | `.0089` | `.729 -> .434` | `.0173 / .0034` |
| `random 1` | `.0130` | `.0088` | **`.0121`** | `.0117` | `.724 -> .414` | `.0170 / .0032` |
| `random 2` | `.0106` | `.0086` | **`.0090`** | `.0088` | `.724 -> .429` | `.0176 / .0034` |
| `random 3` | `.0089` | `.0088` | **`.0081`** | `.0082` | `.724 -> .429` | `.0180 / .0034` |
| *(reread-all bar)* | *`.007–.023`* | | | | | |

- **Pre-registered guesses scored:**
  - Guess 1 (`lived 0–2` in `[.014, .024]`): **CONFIRMED on range** (`.0224, .0161, .0202`; beats Adam on all 3 at `60k` alone `.0191, .0143, .0180`), **missed** beating Adam on 5-look mean (slightly behind by `5–13%`, still beating `polyak` on all 4 lived lives).
  - Guess 2 (`lived 3` in `[.055, .085]`): **REFUTED on 5-look mean (`.1166`)**, **CONFIRMED at `60k` alone (`.0504` < Adam `.0678`!)** — exposing the exact `1/sqrt(t)` late-repair spike mechanism (`repair_frac = 0.596` matches our scaling formula $\sqrt{p/(ot)}/\|e\|_{\text{rms}} \approx 0.60$!).
  - Guess 3 (`random 0–3` in `[.0050, .0080]`, beating both Adam and `polyak`): **PARTIALLY REFUTED** (beat Adam on all 4 lives `.0090, .0121, .0090, .0081` vs `.0119, .0130, .0106, .0089`, beat `polyak` on 2 of 4, stayed at `.0081–.0121` instead of `[.005, .008]` because `repair_frac` stayed `0.42` at `60k`).
  - Guess 4 (measured emergent split: `repair_frac > 0.3` early, `< 0.05` late, `lived 3` strictly smallest late `w` vs lived 0–2 AND random): **CONFIRMED on early (`0.87`) and on `lived 3` < `lived 0–2` (`wW .0142` vs `.022–.025`, `wV .0047` vs `.0071–.0076`)**, **REFUTED on `< 0.05` late** (`0.60–0.66` lived, `0.42` random) **AND REFUTED on `lived 3` < `random`** (red-team catch: `lived 3`'s `wV = .0047` is 38–47% *larger* than `random`'s `.0032–.0034`!).
- **What is done by hand vs Lean:** `OnePassLowerAndProx.lean` formalizes the 1D/2D algebraic proofs (`diag_anisotropy_lower_bound`, `polyak_ruppert_slow_mode_bias`, `polyak_half_is_loose_bound`, `adagrad_sqrt_sum_step`, `adagrad_opt_constant`, `prox_regret_identity`, `prox_tighter_than_explicit`, `diag_le_rank1_zero`). Done by hand: matrix $18\times 18$ Woodbury equivalence (asserted `< 1e-10` numerically), SGD asymptotic variance & Bernoulli induction, Grassmannian dimension count $r_{\text{ask}}(p - r_{\text{ask}})$, and late-repair scaling.


---

## Section 62 — Lower Bounds, Gap Anatomy, Kronecker Bypass & Honest Derived-vs-Chosen Audit (`376adade`, `cb68773c`)

### 1. Structural Lower Bounds & Exact Bypass (`OnePassLowerAndProx.lean` & `KroneckerBypassAndWall.lean`, both verified `LEAN_OK`, zero warnings)

- **Diagonal / unstructured $O(p)$ walls (tightened after red-team):**
  1. `diag_anisotropy_lower_bound` (Lean; SGD variance formula by hand): unaveraged scalar $\gamma/t$ SGD with $O(1/t)$ squared bias decay ($\gamma\lambda_- > 1/2$) pays $> \frac{\kappa}{4} v$ fast-mode excess variance vs $v$ for OLS. *(Bypassed by tail-averaged/accelerated SGD in $2p\text{–}3p$ or structured preconditioning.)*
  2. `polyak_ruppert_slow_mode_bias` (Lean; Bernoulli induction & averaging factor by hand): unaccelerated $\eta \in [0, 1/\lambda_+]$ keeps slow-mode squared bias $\ge \frac{1}{4}\lambda_- d_0^2$ for all $n \le \kappa/2$. *(Bypassed by momentum/accelerated tail-averaging in $\tilde O(\sqrt{\kappa})$.)*
  3. `diag_le_rank1_zero` (Lean): for any coupled rank-1 row $(\phi_1, \phi_2)$ with $\phi_1, \phi_2 \neq 0$, the only nonnegative diagonal matrix $D \preceq \phi\phi^\top$ is $D = 0$, blocking per-row quadratic cancellation.
  4. Unstructured Grassmannian wall (by hand): tracking an unstructured $r_{\text{ask}}$-dim subspace in $\mathbb{R}^p$ needs $r_{\text{ask}}(p - r_{\text{ask}})$ floats ($100p\text{–}300p$ for 569's $r_{\text{ask}} = 69\text{–}361$ of $p = 2,706$). *(SSV19 scope corrected: proves $\Omega(p\log\log(1/\epsilon))$ for isotropic tiny-noise regression, inapplicable here.)*
- **Kronecker bypass on balanced MLPs — AND its own exact walls (`KroneckerBypassAndWall.lean`, Lean):**
  1. *Exact bypass (`kron_budget_24_64_18`):* A 2-layer MLP is not unstructured in $\mathbb{R}^p$. On `24-64-18` ($p = 2,706$, Adam `3p = 8,118`), Layer 2's unweighted Gauss-Newton block is **exact** $I_o \otimes (\sum b_s b_s^\top)$ (`2,145` floats $= 0.79p$) and Layer 1's single-row Gauss-Newton is exact $(D_t^\top D_t) \otimes (x_t x_t^\top)$ (`2,080 + 300 = 2,380` floats $= 0.88p$); with weights, total memory is **`7,231` floats $= 2.67p < 3.00p$ Adam**.
  2. *Width wall (`kron_asymptotic_width_wall`):* For any budget factor $C > 0$, once hidden width $h > C(k + o)$, storing an $h \times h$ factor exceeds $C h(k + o) = O(p)$.
  3. *Non-separable gating wall (`kron_nonseparable_upper_leak`, `kron_nonseparable_lower_zero`):* On an input-gated $2 \times 2$ Hessian $H = \operatorname{diag}(1, 0, 0, 1)$ on $\mathbb{R}^2 \otimes \mathbb{R}^2$, any Kronecker upper cover $G \otimes A \succeq H$ leaks $\ge 2$ precision onto unseen blocks $(1,2),(2,1)$, and any lower cover $G \otimes A \preceq H$ forces $0$ precision on at least one active block.
  4. *Cross-layer wall (`diag_le_rank1_zero` applied to blocks):* Any block-diagonal $(W, V)$ metric drops $H_{WV}$ (`1,797,120` entries $= 664p$ on `24-64-18`) and cannot cancel the rank-1 cross-layer rescaling mode $J = (a, a)$.
- **Kronecker regret identities in Lean (hand steps: matrix AdaGrad trace telescoping $\sum \operatorname{tr}(A_t^{-1/2}\Delta A_t) \le 2\operatorname{tr}(A_T^{1/2})$, trace Cauchy-Schwarz, bounded-iterate assumption, and $18\times 18$ Woodbury equivalence asserted $< 10^{-10}$):** `kron_rank1_cs_cancel`, `shampoo_opt_constant(_min)`, `one_sided_opt_constant(_min)`, `prior_anchored_kron_init`, `sqrt_prior_subadditive`.

### 2. Gap Anatomy (`gap_anatomy_v1.py`, job `53647`, 1m47s GPU — What ANY $O(p)$ Rule Can Reach)

Pure diagnosis on the 4 natural HalfCheetah lives (`h=64, p=2,706`, evaluated on `ep 60..69`):

| Method / Order | `lived 0` | `lived 1` | `lived 2` | `lived 3` | Notes |
|---|---:|---:|---:|---:|---|
| 1-pass `prox_adagrad` `lived_order` (`56k..60k` mean / med / `60k`) | `.0198 / .0188 / .0175` | `.0149 / .0145 / .0134` | `.0196 / .0195 / .0177` | `.1057 / .0610 / .0503` | `lived 3` spikes: `[.1566, .0536, .2070, .0610, .0503]` |
| 1-pass `prox_adagrad` `shuffled_60k` (`56k..60k` mean) | `.0233` | `.0199` | `.0243` | **`.0446`** | Spikes vanish (`[.0470 .0434 .0453 .0433 .0439]`); hurts `0–2` (gait shift) |
| **20-epoch multi-pass $O(p)$ diag Adam** (`mp_adam_60k`, `1.2M` reads) | **`.0169`** | **`.0137`** | **`.0180`** | **`.0349`** | Closes only `15–23%` of Adam→LM gap on `0–2` (`68%` on `3`)! |
| 20-epoch multi-pass $O(p)$ diag Adam (`mp_adam_last15k`, `ep 45..59`) | `.0288` | `.0228` | `.0274` | `.0531` | Worse on all 4 lives |
| **Full $O(p^2)$ Gauss-Newton reread (`lm_60k`)** | **`.0071`** | **`.0063`** | **`.0086`** | **`.0192`** | Still **`2.1–2.4×`** better than 20-epoch diag Adam! |
| Full $O(p^2)$ Gauss-Newton reread (`lm_last15k`, `ep 45..59`) | `.0095` | `.0060` | `.0072` | `.0237` | Beats `lm_60k` on `1–2`, loses on `0, 3` |

- **Pre-registered diagnostic guesses scored:**
  - Guess 1 (`lived 3` spikes `> 0.15` at `56k–59k`): **CONFIRMED** (`.1566` at `56k`, `.2070` at `58k`, `med .0610`, `60k .0503`).
  - Guess 2 (shuffled kills `lived 3` spikes; hurts `0–2` if gait shift matters): **CONFIRMED** (`lived 3` `.1057 -> .0446`; `0–2` worsen `18–34%`).
  - Guess 3 (20-epoch multi-pass diagonal Adam closes `> 60%` of the gap to `lm_60k`): **REFUTED on lives 0–2!** Closed only `15–23%` (`68%` on `lived 3`); **~80% of the 2–3× gap on lives 0–2 is coupled off-diagonal second-order curvature, not lack of rereading**, and single-pass `prox_adagrad` at `60k` (`.0175/.0134/.0177`) already matches 20-epoch multi-pass diagonal Adam!
  - Guess 4 (`lm_last15k` beats `lm_60k`): **REFUTED on lives 0 & 3** (mixed: wins `1–2`, loses `0, 3`).

### 3. Honest Audit: Follows From Objective + Memory Limit vs Chosen

| Piece | Classification | Exact Basis & Honest Caveat |
|---|---|---|
| Linearized proximal step $W_t J_t^\top(I_o + J_t W_t J_t^\top)^{-1} e_t$ | **CONDITIONAL** | Exact minimizer of $\frac{1}{2}\|\Delta\theta\|_{W_t^{-1}}^2 + \frac{1}{2}\|e_t - J_t\Delta\theta\|^2$ *given* $W_t$; linearized only (not exact for nonconvex `tanh`). |
| AdaGrad $\sum g_s^2$ / $\sum G_s G_s^\top$ and $-1/2, -1/4$ powers | **CHOSEN** | Known convex-regret family chosen because $O(1/t)$ cumulative Gauss-Newton locks up on nonlinear nets (item 565). Does **not** follow from squared miss (exp-concave linear optimum is $O(1/t)$ RLS, not $O(1/\sqrt{t})$ AdaGrad). |
| Kronecker shape ($L_W, R_W, R_V$) & mixed 2-sided $W$ / 1-sided $V$ | **CHOSEN** | Borrowed from the 2-layer layout and Shampoo/K-FAC literature. While $J_{V,t}^\top J_{V,t} = I_o \otimes b_t b_t^\top$ and $J_{W,t}^\top J_{W,t} = (D_t^\top D_t)\otimes(x_t x_t^\top)$ are exact per-row algebraic identities of squared miss, selecting these three factors is **not** derived as the optimal $2.67p$-float compression over all writes. |
| Step constants $c_\ell^*$ (`prox_adagrad`, `prox_kron`) | **CONDITIONAL / CHOSEN** | Uniquely minimize the telescoping *upper bound* given bounded iterates $\max_t \|\theta_t - \theta^*\| \le D_\ell$ (unprojected in code); on `lived`, $D_\ell = \sqrt{\frac{3}{2}v_\ell}$ is borrowed from benchmark init scales `v_1, v_2` (not a HalfCheetah prior). |
| Prior anchoring $L_0, R_0, R_{V,0}$ (`prox_kron_v2`) | **CHOSEN (post-hoc)** | Formula matches $P_0 = \operatorname{diag}(1/v_1, 1/v_2)$ cleanly (`prior_anchored_kron_init` in Lean, zero extra dials), but adding it after observing `v1`'s early `wV` is a post-hoc variant (and lost to `v1`). |
| Polyak's `1/2` (`53572`) | **CHOSEN** | Loose linear-convexity bound on noiseless 1D quadratic (`polyak_half_is_loose_bound`), acting empirically as ad-hoc variance damping under $b \neq 0$. |

### 4. Complete Results Across Every Rule Run (Zero Cherry-Picking; All Pre-Registered Guesses Scored)

Protocol identical to `lived_adam_v1.py` (`60,000` rows in lived order, `h=64, p=2,706`, 5-look mean `56k..60k` on `ep 60..69`, plus `60k` alone; stopping variants here per `cb68773c`):

| World | Best-of-5 Adam (`3p`) | `polyak` (`1p`, `53572`) | `prox_adagrad` (`2p`, `53644`) `5-look / 60k` | **`prox_kron_v1`** (`2.67p`, `53658`, 6m) `5-look / 60k` | `prox_kron_v2` (`2.67p`, `53669`, 1m22s) `5-look / 60k` | 20-ep diag Adam (`53647`) | Full $O(p^2)$ `lm_60k` (`53647`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`lived 0`** | `.0198` | `.0238` | `.0224 / .0191` | **`.0159 / .0135`** | `.0184 / .0159` | `.0169` | `.0071` |
| **`lived 1`** | `.0154` | `.0161` | `.0161 / .0143` | **`.0122 / .0108`** | `.0140 / .0122` | `.0137` | `.0063` |
| **`lived 2`** | `.0196` | `.0207` | `.0202 / .0180` | **`.0154 / .0140`** | `.0175 / .0156` | `.0180` | `.0086` |
| **`lived 3`** | `.0678` | `.1352` | `.1166 / .0504` | **`.0751`** (`med .0507`) / **`.0415`** | `.0713` (`med .0523`) / `.0452` | `.0349` | `.0192` |
| **`random 0`** | `.0119` | `.0091` | `.0090 / .0089` | `.0099 / .0099` | **`.0075 / .0075`** | — | `.0040` floor |
| **`random 1`** | `.0130` | `.0088` | `.0121 / .0117` | **`.0076 / .0075`** | `.0085 / .0081` | — | `.0040` floor |
| **`random 2`** | `.0106` | `.0086` | `.0090 / .0088` | **`.0076 / .0073`** | `.0111 / .0108` | — | `.0040` floor |
| **`random 3`** | `.0089` | `.0088` | `.0081 / .0082` | **`.0079 / .0077`** | `.0081 / .0080` | — | `.0040` floor |

- **`prox_kron_v1` (`53658`) pre-registered guesses scored:**
  - Guess 1 (`lived 0–2` beat 1-pass Adam AND 20-ep diag Adam, closing `30–60%` of Adam→LM gap: `[.0110,.0165] / [.0095,.0135] / [.0120,.0175]`): **CONFIRMED on all 3** (`.0159, .0122, .0154` = `31%, 35%, 38%` on 5-look; **`50%, 51%, 51%` at `60k`**: `.0135, .0108, .0140`).
  - Guess 2 (`lived 3` beats Adam in `[.030, .058]`): **REFUTED on 5-look mean (`.0751`)**, **CONFIRMED on median (`.0507`) and `60k` (`.0415`, `54%` of Adam→LM gap)** — identical two outlier rows at `56k` (`.1027`) and `58k` (`.1373`) spiked due to $O(1/\sqrt{t})$ `res_rep = 0.597`.
  - Guess 3 (`random 0–3` beat Adam and `prox_adagrad`, in `[.0055, .0082]`): **PARTIALLY CONFIRMED** (`.0076, .0076, .0079` on `random 1–3`, missed `random 0` `.0099`; beats Adam on all 4 lives).
  - Guess 4 (late `res_rep` drops strictly below `prox_adagrad`; `cond(RV) > 100` on `lived`): **CONFIRMED on `cond(RV)`** (`3,000+` early, `174–189` at `60k` on `lived 0–2`, `68` on `lived 3`, vs `13–14` on `random`); **REFUTED on `res_rep`** (`.60–.66` lived, `.45` random — identical to `prox_adagrad` to 3 decimals; `lin_rep` = `.37–.42` lived, `.25` random).
- **`prox_kron_v2` (`53669`, loser vs `v1`) pre-registered guesses scored:**
  - Guess 1 (prior anchoring slashes `lived` `fut` at `5k` to `< 0.15` and `30k` to `< 0.030`): **REFUTED** (`0.60` at `5k`, `0.14` at `30k`, *worse* than `v1`'s `0.52 / 0.12` — proving early `fut` is `ep 0..30 -> 60..69` policy shift, not unseen-mode explosion!).
  - Guess 2 (`lived 0–2` beat `v1` in `[.0110,.0145] / [.0085,.0115] / [.0110,.0145]`): **REFUTED** (`.0184, .0140, .0175` — still beats 1-pass Adam on all 3, but loses to `v1` because `rho0 = 864` over-damped rare eigenmodes of $R_V$: `cond(RV) 174 -> 72`).
  - Guess 3 (`lived 3` in `[.035, .062]`): **REFUTED on 5-look mean (`.0713`, spikes `[.0960, .1135]`, `med .0523`, `60k .0452`)**.
  - Guess 4 (`random 0–3` in `[.0060, .0085]`): **PARTIALLY REFUTED** (`.0075, .0085, .0111, .0081` — missed `random 2` `.0111`; mean `.0088` vs `v1`'s `.0082`).

### 5. Bottom Line on Lead's Question (`376adade`)
1. **What any diagonal $O(p)$ rule can reach:** `gap_anatomy_v1` shows even **20-epoch multi-pass diagonal Adam** (`1.2M` reads) stops at `.0169, .0137, .0180, .0349` — leaving **`2.1–2.4×`** to full $O(p^2)$ `lm_60k` (`.0071, .0063, .0086, .0192`). One-pass `prox_adagrad` (`2p`) at `60k` (`.0175, .0134, .0177`) already reaches that diagonal multi-pass ceiling.
2. **How much structured $O(p)$-budget (`< 3p` Adam) memory closes:** Borrowing the 2-layer Kronecker layout (`prox_kron_v1`, `2.67p`) beats **both** 1-pass tuned Adam and 20-epoch multi-pass diagonal Adam in one pass on `lived 0–2` (`.0159, .0122, .0154`), closing **31–38% on 5-look mean and 50–54% at `60k` across all four lived lives** (`.0135, .0108, .0140, .0415`) while beating Adam on all 4 random lives.
3. **Why a `1.6–2.2×` gap to `lm_60k` still remains** (notice the ratio is identical **`1.8×`** on stationary realizable isotropic `random` `.0075/.0041` and on `lived 0–3` `60k`!): (a) $O(1/\sqrt{t})$ AdaGrad leaves `lin_rep = .25–.42` (`res_rep = .45–.66`) at `60k`, causing `lived 3`'s outlier spikes and unfinished convergence — whereas $O(1/t)$ cumulative Gauss-Newton locks up on nonlinear nets without a forgetting dial (565); (b) Kronecker drops cross-layer $H_{WV}$ (`664p`) and non-separable gated $H_{WW}$ (`kron_nonseparable_*`); (c) no rule in this section was derived purely from whole-life squared miss + memory limit without borrowing AdaGrad and the Kronecker layer shape.
