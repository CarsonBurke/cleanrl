# The Cheapest Tractable BAMDP Approximation for Deterministic Continuous Control

**Goal:** Identify the *minimal-cost* algorithm that achieves a provable approximation to the Bayes-optimal
regret on deterministic continuous control (HalfCheetah-v4, Hopper-v4, Walker2d-v4), and prove both:
1. **Minimality (lower bounds):** dropping any single component incurs provably large regret;
2. **Sufficiency & cost (upper bound):** keeping only those components achieves finite / near-optimal
   Bayes regret at $O(d^2)$ belief cost with zero belief-tree search and zero free exploration knobs.

---

## 1. Setting

A deterministic episodic MDP over $E$ episodes of length $K$ ($T = E K$ total steps), state $s \in \mathbb{R}^{d_s}$,
action $a \in \mathcal{A} \subset \mathbb{R}^{d_a}$, reward $r(s, a)$ (or appended as coordinate $d_s + 1$ of the
transition), and unknown deterministic transition
$$s_{t+1} = s_t + W^* \phi(s_t, a_t) + \epsilon_{\text{approx}}(s_t, a_t), \qquad W^* \in \mathbb{R}^{d_s \times d},$$
where $\phi: \mathbb{R}^{d_s} \times \mathcal{A} \to \mathbb{R}^d$ satisfies $\|\phi(s, a)\|_2 \le L_\phi$,
$\|\epsilon_{\text{approx}}(s, a)\|_2 \le \epsilon$, and the prior is $W^* \sim \mathcal{N}(0, \Sigma_{\text{out}} \otimes G_0^{-1})$
with $G_0 \succeq \lambda_0 I_d \succ 0$ and $\Sigma_{\text{out}} \preceq \sigma_{\text{out}}^2 I_{d_s}$.

---

## 2. Minimality Lower Bounds (What You Cannot Drop)

Every simplification below removes one component and creates an exact failure mode:

### Proposition 1 (Bootstrap Aliasing — Model-Free $Q^\pi$ Beliefs Fail)
*Claim:* Any learner that maintains its belief solely over on-policy values $Q^\pi(s, a)$ updated from 1-step TD
targets $y_t = r_t + \gamma V^{\pi_t}(s_{t+1})$ can permanently lock out the optimal action in a deterministic MDP.

*Proof:* Consider a 2-step deterministic tree from $s_0$: action $a_{\text{safe}}$ pays $0.5$ and terminates;
action $a_{\text{opt}}$ pays $0$ and transitions to $s_1$, where $b_{\text{bad}}$ pays $0$ and $b_{\text{good}}$
pays $1.0$ ($\gamma = 1$). Suppose initially $\pi_0(s_1) = b_{\text{bad}}$, so $V^{\pi_0}(s_1) = 0$.
Executing $a_{\text{opt}}$ at $s_0$ yields the deterministic TD target $y_0 = 0 + V^{\pi_0}(s_1) = 0$.
A deterministic-world Bayesian critic conditioning on $(s_0, a_{\text{opt}}) \mapsto y_0 = 0$ sets posterior mean
$\hat Q(s_0, a_{\text{opt}}) = 0 < 0.5$ and posterior variance $\sigma^2(s_0, a_{\text{opt}}) = 0$.
Thereafter $\hat Q(s_0, a_{\text{opt}}) + \beta \sigma(s_0, a_{\text{opt}}) = 0 < 0.5$ for every $\beta \ge 0$:
the agent never revisits $s_1$, never discovers $b_{\text{good}}$, and suffers linear regret $0.5 E$.
By contrast, transition observations $(s_0, a_{\text{opt}}) \mapsto (s_1, 0)$ are policy-independent and never
go stale when $\pi_t$ improves (and extract $d_s + 1$ equations per step rather than $1$). ∎

### Proposition 2 (Minimal Belief Complexity Is $O(d^2)$ Action-Conditional Precision)
*Claim:* None of the following cheaper belief surrogates suffice:
1. **State-only belief** $G_t = \sum \phi(s_\tau)\phi(s_\tau)^\top$ (dropping $a$): on the 1-state quadratic
   $r(a) = b + \theta^\top a - \frac{1}{2}\|a\|^2$, $\phi(s) \equiv 1$ gives identical information value for all
   actions $a$, yielding zero exploration and linear regret $\Omega(T)$.
2. **Diagonal / residual-only optimizer state** ($O(d)$): if an observation matches the prior mean ($g = 0$),
   diagonal gradient accumulators cannot distinguish visited from unvisited directions (strictly positive
   irreducible loss; empirically off by 48× on neural refits in Job 1471).
3. **Finite empirical particle cloud** ($M$ sampled worlds): on independent continuous $(x, y) \sim U[-1, 1]^2$
   where $x$ is observed before betting on $\operatorname{sign}(y)$, finite-particle conditioning identifies the
   sampled row via $x$ and assigns spurious information value $\to 1/2$ as $M \to \infty$, when the true value
   is $0$.
4. **Single-head optimistic mean shift** ($Q(x) = m^*(H) + f(x)$, $O(1)$ extra state): between two visited points
   with kernel correlation $r$, the retained optimism weight $1 - k^\top K^{-1}\mathbf{1} = (1-\sqrt{r})^2/(1+r)
   = O(\delta^4)$ collapses relative to true conditional std $\sqrt{(1-r)/(1+r)} = O(\delta^2)$ (53× smaller
   at $r = 0.8$; Job 1480).

Hence an action-conditional $d \times d$ precision matrix $G_t = G_0 + \frac{1}{\sigma^2}\sum_{\tau < t} \phi(s_\tau, a_\tau)\phi(s_\tau, a_\tau)^\top$
with $O(d^2)$ memory and $O(d^2)$ rank-1 update cost is the **cheapest non-collapsing belief representation**. ∎

### Proposition 3 (Decision-Sensitivity Filtering Is Necessary)
*Claim:* Adding an unweighted transition-uncertainty bonus $+\beta \sigma_t(s, a)$ directly to rewards incurs
linear regret $\Omega(T)$ in the presence of decision-irrelevant state dimensions; filtering by $\nabla_{s'} V$
eliminates irrelevant dimensions identically.

*Proof:* Augment any MDP with an uncontrollable or irrelevant state coordinate $s_{\text{irrel}}$ driven by an
action $a_{\text{tv}}$ with reward $0$ and unvisited features $\phi_{\text{tv}}$ (yielding $\sigma_t > 0$) while
a safe action yields $r_{\text{safe}} > 0$. Whenever $\beta \sigma_t > r_{\text{safe}}$, unweighted optimism
prefers $a_{\text{tv}}$. By contrast, for any value function $V(s')$ independent of $s'_{\text{irrel}}$,
$\frac{\partial V}{\partial s'_{\text{irrel}}} = 0$, so maximizing $V(s' + \beta \sigma_t u)$ over $\|u\|_2 \le 1$
assigns $u_{\text{irrel}}^* = 0$ and **zero** value gain to uncertainty along $s_{\text{irrel}}$. ∎

---

## 3. The Cheapest Tractable Approximation: Optimistic Posterior Dynamics (OPD)

Carry **only** $(\hat W_t, G_t^{-1}) \in \mathbb{R}^{d_s \times d} \times \mathbb{S}_{++}^{d \times d}$:
- **Update (per real step $t$, $O(d^2)$):**
  $$G_{t+1}^{-1} = G_t^{-1} - \frac{G_t^{-1}\phi_t \phi_t^\top G_t^{-1}}{\sigma^2 + \phi_t^\top G_t^{-1}\phi_t}, \qquad
    \hat W_{t+1} = \hat W_t + \frac{(\Delta s_t - \hat W_t \phi_t)\phi_t^\top G_t^{-1}}{\sigma^2 + \phi_t^\top G_t^{-1}\phi_t}.$$
- **Scalar uncertainty query ($O(d^2)$):** $\sigma_t(s, a) := \sqrt{\phi(s, a)^\top G_t^{-1}\phi(s, a)}$.
- **Single Augmented Deterministic Control Problem (episode $e$, zero belief-tree branching):**
  $$\tilde V_e(s_0, K) := \max_{\pi,\; \|u_\tau\|_2 \le 1} \sum_{\tau=0}^{K-1} r(s_\tau, a_\tau)
    \quad\text{s.t.}\quad
    s_{\tau+1} = s_\tau + \hat W_e \phi(s_\tau, a_\tau) + \big(\beta_e \sigma_e(s_\tau, a_\tau) + \epsilon\big)\, u_\tau.$$
  *(First-order closed form, zero extra action dimensions: $u_\tau^* = \nabla_{s'}\tilde V_e / \|\nabla_{s'}\tilde V_e\|_2$,
  which replaces $\|u_\tau\| \le 1$ with the exact Bellman bonus $+(\beta_e \sigma_e(s_\tau, a_\tau) + \epsilon)\|\nabla_{s'}\tilde V_e\|_2$.)*

---

## 4. Main Theorem (Exact Regret & Cost Guarantee of OPD)

**Theorem (Bayes Regret of Optimistic Posterior Dynamics).**
Assume $\tilde V_e(\cdot, k)$ is $L_{\tilde V}$-Lipschitz in state for all $e, k$, and choose confidence radius
$\beta_T = \sigma_{\text{out}}\sqrt{d_s + 2\sqrt{d_s \log(T/\delta)} + 2\log(T/\delta)}$ with $\delta = 1/T$.
Let $\text{Regret}(T) := \mathbb{E}_{W^*}\!\left[\sum_{e=1}^E \big(V^*(s_{e,0}, K; W^*) - J(\pi_e; W^*)\big)\right]$.

1. **(Exact realizable deterministic case, $\epsilon = 0$, exact projection $\sigma \to 0^+$):**
   - Updating $G_e$ once per episode: **at most $d$ episodes out of $E$ can ever have positive regret**
     (every remaining episode achieves exact zero regret), so
     $$\text{Regret}(T) \;\le\; d \cdot K \cdot r_{\max} \quad (\text{finite constant, } O(1) \text{ in } E).$$
   - Updating $G_t$ online every step (re-solving after each real step): **at most $d$ individual steps** out of $T$
     have $\sigma_t > 0$, giving $\text{Regret}(T) \le 2 d L_{\tilde V} \beta_T \sigma_{\max} + O(1)$.

2. **(Misspecified deterministic case, $\epsilon > 0$, setting $\sigma = \epsilon$ and updating $G_t$ online every step):**
   Let $C_T := \frac{d}{\log 2}\log\!\left(1 + \frac{T L_\phi^2}{d \epsilon^2 \lambda_0}\right)$. Then:
   $$\text{Regret}(T) \;\le\; 2 L_{\tilde V} \beta_T \Big(\sigma_{\max}\, C_T + \epsilon \sqrt{T\, C_T}\Big) + 2 L_{\tilde V}\, T \epsilon + O(K r_{\max}).$$

3. **(Per-step computational cost of the belief):**
   $O(d^2)$ FLOPs and $O(d^2 + d_s d)$ memory — independent of horizon $T$ and episode count $E$.

### Proof

**Step 1 (High-probability confidence ellipsoid).**
Conditional on $\mathcal{H}_t$, each row of $(W^* - \hat W_t)\phi_t / \sigma_t(s_t, a_t)$ is standard Gaussian scaled
by $\Sigma_{\text{out}}^{1/2}$, so $\|(W^* - \hat W_t)\phi_t\|_2^2 / (\sigma_{\text{out}}^2 \sigma_t^2)$ is
stochastically dominated by $\chi^2_{d_s}$. By the $\chi^2$ tail bound
$\mathbb{P}(\chi^2_{d_s} > d_s + 2\sqrt{d_s x} + 2x) \le e^{-x}$ with $x = \log(T/\delta)$ and a union bound over
the $T$ realized steps, the event
$$\mathcal{G} := \Big\{\forall t < T:\; \|(W^* - \hat W_t)\phi_t\|_2 \le \beta_T \sigma_t(s_t, a_t)\Big\}$$
holds with probability $\ge 1 - \delta$. Choosing $\delta = 1/T$ contributes at most $\delta \cdot E K r_{\max} = K r_{\max}$
(or $O(1)$ per episode) to expected regret.

**Step 2 (Optimism on $\mathcal{G}$).**
For any episode $e$, on $\mathcal{G}$ the true transition satisfies
$\|s_{t+1} - (s_t + \hat W_e \phi_t)\|_2 = \|(W^* - \hat W_e)\phi_t + \epsilon_{\text{approx}}\|_2 \le \beta_T \sigma_e(s_t, a_t) + \epsilon$.
Hence executing $\pi^*(W^*)$ along the real dynamics is feasible in the augmented MDP with some $\|u_\tau\|_2 \le 1$, so
$$\tilde V_e(s_{e,0}, K) \;\ge\; V^*(s_{e,0}, K; W^*).$$

**Step 3 (Exact simulation telescoping).**
Along the real trajectory $(s_{e,\tau}, a_{e,\tau})$ of $\pi_e$ in $W^*$, let $\tilde s_{e,\tau+1}$ be the
augmented next state produced by $(a_{e,\tau}, u_{e,\tau}^*)$. By Bellman optimality of $\tilde V_e$:
$$\tilde V_e(s_{e,\tau}, K-\tau) - \tilde V_e(s_{e,\tau+1}, K-\tau-1)
  = r(s_{e,\tau}, a_{e,\tau}) + \Big[\tilde V_e(\tilde s_{e,\tau+1}, K-\tau-1) - \tilde V_e(s_{e,\tau+1}, K-\tau-1)\Big].$$
Summing $\tau = 0, \dots, K-1$ telescopes $\tilde V_e(s_{e,0}, K) - 0$ on the left and gives
$$V^*(s_{e,0}, K; W^*) - J(\pi_e; W^*) \;\le\; \tilde V_e(s_{e,0}, K) - J(\pi_e; W^*)
  \;=\; \sum_{\tau=0}^{K-1} \Big[\tilde V_e(\tilde s_{e,\tau+1}, K-\tau-1) - \tilde V_e(s_{e,\tau+1}, K-\tau-1)\Big].$$
By $L_{\tilde V}$-Lipschitzness and triangle inequality on $\mathcal{G}$:
$$\tilde V_e(\tilde s_{e,\tau+1}) - \tilde V_e(s_{e,\tau+1})
  \;\le\; L_{\tilde V}\|\tilde s_{e,\tau+1} - s_{e,\tau+1}\|_2
  \;\le\; 2 L_{\tilde V}\big(\beta_T \sigma_e(s_{e,\tau}, a_{e,\tau}) + \epsilon\big).$$

**Step 4 (Exact realizable bound, part 1).**
When $\epsilon = 0$ and $\sigma \to 0^+$, $G_e^{-1}$ projects onto the orthogonal complement $\mathcal{S}_e^\perp$
of all previously observed feature vectors $\mathcal{S}_e = \operatorname{span}\{\phi_\tau : \tau < e\}$.
If every step $\tau$ of episode $e$ has $\phi_{e,\tau} \in \mathcal{S}_e$, then $\sigma_e(s_{e,\tau}, a_{e,\tau}) = 0$
for all $\tau$, so by Step 3 episode $e$ has **zero** regret. Contrapositively, every episode with positive regret
must visit at least one $\phi_{e,\tau} \notin \mathcal{S}_e$, increasing $\dim(\mathcal{S}_e)$ by at least $1$.
Since $\dim(\mathcal{S}_e) \le d$, at most $d$ episodes can have positive regret. With per-step updates, at most
$d$ individual steps can have $\sigma_t > 0$, bounding total regret by $2 d L_{\tilde V} \beta_T \sigma_{\max}$.

**Step 5 (Misspecified elliptical potential bound, part 2).**
With per-step updates and $\sigma = \epsilon > 0$, each rank-1 update multiplies the determinant by
$\det(G_{t+1}) = \det(G_t)(1 + \sigma_t^2/\epsilon^2)$. By AM–GM on the eigenvalues of $G_0^{-1/2} G_T G_0^{-1/2}$:
$$\log\frac{\det(G_T)}{\det(G_0)} \;\le\; d \log\!\left(\frac{1}{d}\operatorname{tr}(G_0^{-1/2} G_T G_0^{-1/2})\right)
  \;\le\; d \log\!\left(1 + \frac{T L_\phi^2}{d \epsilon^2 \lambda_0}\right) = C_T \log 2.$$
Split steps into $\mathcal{B} = \{t < T : \sigma_t > \epsilon\}$ and $\mathcal{B}^c = \{t < T : \sigma_t \le \epsilon\}$:
- On every $t \in \mathcal{B}$, $\log(1 + \sigma_t^2/\epsilon^2) > \log 2$, so $|\mathcal{B}| \le C_T$, contributing
  at most $2 L_{\tilde V}\beta_T \sigma_{\max} C_T$.
- On every $t \in \mathcal{B}^c$, $x := \sigma_t^2/\epsilon^2 \in [0, 1]$ satisfies $x \le \frac{1}{\log 2}\log(1 + x)$,
  so $\sum_{t \in \mathcal{B}^c} \sigma_t^2 \le \epsilon^2 C_T$. By Cauchy–Schwarz,
  $\sum_{t \in \mathcal{B}^c} \sigma_t \le \epsilon \sqrt{T C_T}$.
Summing the three contributions ($\mathcal{B}$, $\mathcal{B}^c$, and the $2 L_{\tilde V}\epsilon$ floor per step)
yields part 2. ∎

---

## 5. Horizon Calibration & Honest Gaps (Zero Delusion)

1. **Zero-knob horizon scaling:** Replacing the worst-case union-bound $\beta_T$ by the exact deterministic
   indifference quantile $\beta_e = z^*(H_{\text{rem}})$ solving $z^*/(\phi(z^*) - z^*\Phi(-z^*)) = H_{\text{rem}} - 1$
   matches exact BAMDP DP (`0.000000` gap on deterministic Deep-Sea and 8-arm Pandora's Box, Job 1480),
   comes within 6% of exact correlated KG on smooth 1-D GPs (`3.799` vs `3.584`), and decays smoothly to $0$
   as $H_{\text{rem}} \to 1$.

2. **Exact remaining gaps (where OPD is NOT Bayes-optimal):**
   - **One-shot safe probing / irreversible failure:** Optimism tests a plausible high-return maneuver directly
     rather than paying a tiny sensor cost to rule out a catastrophic crash first. On HalfCheetah (reversible,
     no early termination), each refuted hypothesis costs at most one excursion; on Hopper/Walker2d (terminal
     falls), pure optimism risks avoidable early falls unless paired with a conservative immediate step.
   - **Learned representation $\phi_\psi(s, a)$:** Real MuJoCo tasks lack a fixed linear feature map; when $\phi_\psi$
     is trained online (with auto-discovered symplectic $(q, v)$ structure), $G_t$ must be periodically recomputed
     over the replay buffer (for $N \le 20\text{k}, d = 128$, one GPU matmul takes $< 1\text{ ms}$).
   - **Planning suboptimality:** The theorem assumes $\tilde V_e$ is solved; in practice, solving $\tilde V_e$
     requires differentiable trajectory shooting or an imagination-trained pathwise actor-critic.

---

## 6. Why Short-Horizon Belief-Conditioned Bootstrapping Fails from a Cold Start

Suppose instead of OPD one uses a $b$-conditioned critic $V_\phi(s, b)$ bootstrapped over an imagined horizon $K$:
$$J_K(\pi; s_t, b_t) = \mathbb{E}\!\left[\sum_{j=0}^{K-1} r(s_{t+j}, a_{t+j}) + V_\phi(s_{t+K}, b_{t+K})\right].$$

### Proposition 4 (Payback-Amplification Lower Bound on $K$)
*Claim:* If $V_\phi(s, b)$ is initialized to any belief-flat / non-adaptive policy value
$V_\phi(s, b) = \mathbb{E}_{\theta \sim b}[v(s; \theta)]$ (so $\nabla_\Sigma V_\phi \equiv 0$), then
bootstrapping can ignite ($\nabla_\Sigma V^{\pi^*_K} \ne 0$) **only if**
$$K \;\ge\; K_{\min} := \tau_{\text{sep}} + \left\lceil \frac{c_{\text{probe}}}{\Delta r_{\text{harv}}} \right\rceil \tau_{\text{harv}},$$
where $\tau_{\text{sep}}$ is the minimum steps to reveal the decision-relevant bit, $c_{\text{probe}}$ is its
immediate opportunity cost, and $\Delta r_{\text{harv}}$ is the expected net surplus per $\tau_{\text{harv}}$-step
harvesting cycle after revelation. For every $K < K_{\min}$, the non-adaptive (zero-exploration) policy is the
exact global maximizer of $J_K$, making $\nabla_\Sigma V_\phi \equiv 0$ a permanent fixed point.

*Proof:* By the tower property on the belief martingale $b_{t+K}$,
$\mathbb{E}[V_\phi(s_{t+K}, b_{t+K}) \mid s_t, b_t] = \mathbb{E}_{\theta \sim b_t}[v(s_{t+K}; \theta)]$, which
gives zero value to belief shrinkage $b_t \to b_{t+K}$. Consequently, any probe must fully repay $c_{\text{probe}}$
from raw rewards strictly inside the $K$-step window, requiring at least $\lceil c_{\text{probe}} / \Delta r_{\text{harv}} \rceil$
post-separation harvesting cycles. ∎

*Exact numeric verification:* On 6-step `Beta(1, 9)` Deep-Sea (step cost $0.03$, trip $0.15$), $\tau_{\text{sep}} = 6$,
$\tau_{\text{harv}} = 6$, $c_{\text{probe}} = 0.05$, $\Delta r_{\text{harv}} = 0.10(2/11 - 0.15) = 0.003182$, so
$\lceil c_{\text{probe}}/\Delta r_{\text{harv}} \rceil = 16$ and $K_{\min} = 17 \times 6 = \mathbf{102}$ steps
(at $E = 16$ episodes, $V_R = -0.00227 < 0$; at $E = 17$, $V_R = +0.00091 > 0$). Initializing $V_\phi$ with a
strictly convex-in-$b$ upper bound (such as $\mathbb{E}_{\theta \sim b}[V^*(s; \theta)]$ or OPD's $\tilde V$)
breaks the fixed point at iteration 0 and collapses $K_{\min}$ back to $\tau_{\text{sep}}$.

### Proposition 5 (Symmetric-Saddle Trap and Exact Fixed-Radius Escape)
On $r(a) = b + \theta a - \frac{1}{2}a^2$ ($b \sim \mathcal{N}(0, \tau^2)$, $\theta \sim \mathcal{N}(0, v)$,
$0 < \tau < \sqrt{h}\,v$), $J(a_0) = -\frac{1}{2}a_0^2 + \frac{h}{2}\frac{v^2 a_0^2}{\tau^2 + v a_0^2}$ is even,
so both $J'(0) = 0$ (strict local minimum since $J''(0) = hv^2/\tau^2 - 1 > 0$) and
$\left.\frac{\partial}{\partial \mu}\mathbb{E}_{\xi \sim \mathcal{N}(0,1)}[J(\mu + \sigma\xi)]\right|_{\mu=0} = 0$
for **every** $\sigma > 0$. Exact gradient ascent on a Gaussian policy from $\mu = 0$ therefore never breaks
symmetry and converges to the strictly suboptimal Gaussian $\sigma^*$ (concavity loss across random radii).
A fixed-radius two-point policy $a_0 = \mu + \xi u$ ($\xi \in \{-1, +1\}$ uniform, $\|u_0\| = \varepsilon > 0$)
satisfies $\left.\frac{\partial}{\partial(\|u\|^2)}\mathbb{E}[J(\xi u)]\right|_{u=0} = \frac{1}{2}(hv^2/\tau^2 - 1) > 0$
and converges at $\mu = 0$ to the **exact** Bayes optimum $\|u^*\| = \sqrt{\sqrt{h}\tau - \tau^2/v}$. ∎
