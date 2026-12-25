# Near-Optimal Bayes-Adaptive Control in Deterministic MDPs: Theory, Lean 4 Formalization, and Value-Based Comparison

**Files in this directory:**
- `MDPTheory.lean` — Core Lean 4 + Mathlib formalization (32 verified theorems, 0 `sorry`, 0 warnings, standard axioms only; checked in ~4.7 s).
- `Counterexamples.lean` — Standalone Lean 4 counterexamples and separations (6 verified theorems, 0 `sorry`, 0 warnings, standard axioms only; checked in ~2.1 s).
- `REPORT.md` — This report.

**Verification command** (from `/home/marvin/.cache/lean-session-theory/proj`):
```bash
export ELAN_HOME=/home/marvin/.cache/lean-session-theory/elan; export PATH=$ELAN_HOME/bin:$PATH
cd /home/marvin/.cache/lean-session-theory/proj
lake env lean /home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/mdp/MDPTheory.lean
lake env lean /home/marvin/Documents/repositories/cleanrl/benchmarks/session_theory_v1/neon/mdp/Counterexamples.lean
```

---

## 1. Epistemic Classification Summary

### 1.1 Machine-Checked (Lean 4 + Mathlib)
Every theorem below compiles with zero `sorry`, zero new axioms, zero `native_decide`, and verified `#print axioms` output containing only `[propext, Classical.choice, Quot.sound]` (or no axioms):

| Topic | Lean Theorems | File |
|---|---|---|
| Exact (0-scale) eluder dimension & structural bounds | `eluderDimLe_iff_no_succ`, `EluderDimLe.mono`, `eluderDimLe_linear_affine`, `eluderDimLe_linear`, `eluderDimLe_comp_injective`, `eluderDimLe_prod`, `eluderDimLe_pi`, `eluderDimLe_finite_domain`, `eluderDimLe_finite_class` | `MDPTheory.lean` |
| Deterministic MDP rollouts, first divergence & midway span-exit | `trajState_openLoop_trajAction`, `episodeReturn_le_optimalReturn`, `exists_first_divergence`, `finrank_lt_of_divergence`, `finrank_lt_of_predicted_span_exit` | `MDPTheory.lean` |
| Optimistic planning (general finite-eluder & linear vector-valued, exact & near-maximizers, varying start states) | `card_suboptimal_episodes_le`, `total_regret_le`, `sum_geom_tol_le`, `total_regret_exact_le`, `linear_mdp_suboptimal_and_regret` | `MDPTheory.lean` |
| Existence of near-maximizers & compactness existence of exact maximizers | `exists_near_optimistic_pair`, `exists_exact_optimistic_plan`, `exists_exact_optimistic_plan_linear` | `MDPTheory.lean` |
| Unknown linear & finite-eluder rewards (shared features, separate features, episode-end-only trajectory feedback) | `card_suboptimal_unknown_step_reward_joint_le`, `card_suboptimal_unknown_step_reward_le`, `linear_unknown_step_reward_shared`, `card_suboptimal_unknown_traj_reward_le`, `eluderDimLe_linear_traj_sum` | `MDPTheory.lean` |
| BAMDP additive bound against all causal intra-episode adaptive (and randomized) policies | `adaptiveTotalReturn_le_sum_optimal`, `nearOptimisticPolicy_regret_le`, `exactOptimisticPolicy_regret_le`, `bamdp_additive_bound_finite`, `bamdp_additive_bound_finite_exact`, `bamdp_fixed_start_upper_bound`, `bamdp_additive_bound_measure`, `randomized_policy_bound_measure` | `MDPTheory.lean` |
| Value-based Optimistic Constraint Propagation (OCP; Wen & Van Roy 2013/2017) | `VStar_zero_eq_optimalReturn`, `ocpStep_valid_and_progress`, `ocp_card_suboptimal_le`, `ocp_total_regret_le` | `MDPTheory.lean` |
| Concrete satisfiable instances (non-vacuity) | `concrete_vector_linear_mdp_exact_and_bamdp` ($d=2, m=3, H=3$, nonlinear reward, compact $\mathcal{W}_0$, exact BAMDP gap $\le 6$), `concrete_value_based_ocp` ($H=2, d=2$, $\le 4$ suboptimal episodes) | `MDPTheory.lean` |
| Counterexamples & separations | `unconstrained_mdp_no_maximizer`, `unconstrained_bandit_unbounded_optimistic`, `tsBayesRegret_closed_form`, `thompson_exceeds_d_Delta_world`, `thompson_approaches_two_d_Delta_world`, `linear_dynamics_nonlinear_QStar`, `endogenous_start_linear_regret` | `Counterexamples.lean` |

### 1.2 Paper Proofs Only (Not Formalized in Lean)
- **Explore-unspanned-first rule for unconstrained unknown linear rewards ($\Theta = \mathbb{R}^{d_r}$):** Section 5.4 proves on paper that extending optimistic planning to $+\infty$ (exploring any policy whose predicted trajectory visits an unspanned $\phi$ or $\psi$, or unspanned summed feature $\Psi$) yields at most $d_T + d_r$ suboptimal episodes even without a bounded constraint set $\Theta_0$.
- **Sharp corrected upper bounds for Thompson sampling:** Section 8 proves on paper that Thompson sampling satisfies expected regret $\le d \cdot \Delta_{\text{global}}$ (under global cross-world return range) and $\le 2 d \cdot \Delta_{\text{world}}$ (under per-world return range, matching our machine-checked $2(1-p)(1-(1-p)^N)$ lower bound).
- **Variable-length / state-dependent early termination:** Section 3.3 notes on paper that episodes terminating early under a known state-dependent stopping rule preserve the first-divergence bound.
- **Tightness of $\Omega(H d_Q)$ in value-based OCP, Bellman-residual eluder dimension, and literature comparison** (Russo & Van Roy 2013; Wen & Van Roy 2013, 2017; Du et al. 2020; Jin et al. 2021): Section 7.
- **Integrability of `nearOptimisticPolicy` on uncountable probability spaces:** In `bamdp_additive_bound_measure`, integrability of the return of the `Classical.choose`-defined optimistic policy is taken as an explicit hypothesis (`hint_pol`); no measurability hypothesis is needed in the finite-support theorems `bamdp_additive_bound_finite` and `bamdp_additive_bound_finite_exact`.

### 1.3 Conjectures / Open Points
1. **Borel-measurable exact optimistic selector on general Polish spaces:** Under compact metrizable $(\mathcal{W}_0, A)$ and continuous $(\phi, R)$, Berge's maximum theorem / Kuratowski–Ryll-Nardzewski measurable selection should yield a Borel-measurable exact optimistic policy (discharging `hint_pol` automatically for bounded continuous $R$ on any Borel prior $\mu$); not formalized here.
2. **Model-free value-based learning in infinite-horizon discounted deterministic MDPs without Bellman completeness:** Finite-horizon OCP relies critically on anchoring exact equality constraints at the terminal horizon $V^*_H = 0$. Whether any model-free algorithm achieves a constant $O(\dim_E^0(\mathcal{Q}))$ mistake bound in infinite-horizon discounted deterministic MDPs under realizability $Q^* \in \mathcal{Q}$ alone (without Bellman completeness) is conjectured false / open.
3. **Sub-constant gap to $V^*_N$ on symmetric priors:** Because the Bayes-adaptive optimum $V^*_N$ itself pays exploration cost relative to the clairvoyant benchmark $N \cdot \mathbb{E}[V^*(\theta)]$, the true gap $V^*_N - V_N^{\text{opt}}$ may be strictly smaller than $d \cdot \Delta$ on structured prior families; we only prove the tight clairvoyant comparison bound $d \cdot \Delta$.

### 1.4 False or Underspecified Claims in `PROBLEM.md`
1. **Thompson sampling bound `<= d * Delta` is FALSE under the per-world reading of $\Delta$:**
   `PROBLEM.md` defines `Delta = an upper bound on max R - min R` and claims for the Thompson form: *"so expected regret comes only from span-increasing episodes: also `<= d * Delta`."*
   - If $\Delta = \Delta_{\text{world}} := \sup_\theta (\max_x R_\theta(x) - \min_x R_\theta(x))$ (the natural reading of $\max R - \min R$ for a world $R_\theta$, and all that Optimism requires), this claim is **FALSE**.
   - **Machine-checked counterexample** (`thompson_exceeds_d_Delta_world`, `thompson_approaches_two_d_Delta_world`): Take $d = 1$, $X = \{\text{false}, \text{true}\}$, $\phi(\text{false}) = 0$, $\phi(\text{true}) = 1$, $R_\theta(x) = \theta \phi(x)$, and prior $\mathbb{P}(\theta = +1) = p$, $\mathbb{P}(\theta = -1) = 1 - p$. In both worlds, $\max_x R_\theta(x) - \min_x R_\theta(x) = 1 = \Delta_{\text{world}}$. Playing `false` returns $0$ in both worlds and leaves the posterior unchanged, so Thompson sampling has exact Bayesian expected regret
     $$\mathbb{E}[\mathrm{Regret}_N] = 2(1-p)\big(1 - (1-p)^N\big).$$
     At $p = 1/4, N = 4$, this equals $525/512 \approx 1.0254 > 1 = d \cdot \Delta_{\text{world}}$ (while Optimism achieves worst-case regret $1$ and expected regret $3/4$). As $p \to 0, N \to \infty$, Thompson regret approaches $2 = 2 d \cdot \Delta_{\text{world}}$.
   - **Why the proof sketch in `PROBLEM.md` fails:** Probability matching gives $\mathbb{E}[\max_x R_\theta - R_\theta(x_t)] = \mathbb{E}[(R_{\theta'_t}(x_t) - R_\theta(x_t)) \mathbf{1}_{E_t}]$, where $R_{\theta'_t}(x_t) - R_\theta(x_t)$ compares returns across **two different** worlds $\theta'_t \neq \theta$. That difference is NOT bounded by $\Delta_{\text{world}}$; it can reach $2 \Delta_{\text{world}}$ (or $\Delta_{\text{global}} := \sup_{\theta, x} R_\theta(x) - \inf_{\theta, x} R_\theta(x)$).
   - **Correction:** The bound $\le d \cdot \Delta_{\text{global}}$ is TRUE for global cross-world range $\Delta_{\text{global}}$ (automatic in known-bounded-reward MDPs), and under $\Delta_{\text{world}}$ the sharp Thompson bound is $2 d \cdot \Delta_{\text{world}}$.

2. **Exact optimistic maximizer need not exist over unconstrained $W$ or $\theta$:**
   - *MDP form ("Plan optimistically over all consistent $W$"):* Over all $W \in \mathbb{R}^{m \times d}$ without a compact constraint set $\mathcal{W}_0$, an exact maximizer need not exist even when $d = 1$, $|A| = 1$, $H = 2$, and the known reward is smooth and bounded in $[0, 1)$ (`unconstrained_mdp_no_maximizer`: $r(s) = 1 - (1 + s^2)^{-1}$, $\phi \equiv 1$, return $R(W) = 1 - (1 + W^2)^{-1}$ increases strictly with $|W|$ and never attains $1$).
   - *Bandit form ("keep every $\theta$ consistent with all observations; play $x_t$ maximizing $\max_{\text{consistent }\theta} R_\theta(x)$"):* Over unconstrained $\theta \in \mathbb{R}^d$, $\sup_{\text{consistent }\theta} \langle \theta, \phi(x) \rangle = +\infty$ for any unspanned feature (`unconstrained_bandit_unbounded_optimistic`), so the maximum does not exist.
   - *BAMDP Corollary ("for every prior"):* In the linear bandit setting, a prior-independent finite $\Delta$ cannot exist for unbounded priors (e.g., Gaussian prior on $\mathbb{R}^d$ with $\phi \neq 0$); one gets $d \cdot \mathbb{E}[\Delta(\theta)]$ instead. By contrast, in the known-bounded-reward MDP with $R(\tau) \in [R_{\min}, R_{\max}]$, $\Delta = R_{\max} - R_{\min}$ genuinely holds uniformly for every prior on $W$.

3. **"Fixed start" in the MDP form is unnecessarily restrictive (and exogenous vs. endogenous starts must be distinguished):**
   The bound of at most $d$ suboptimal episodes holds verbatim for **arbitrary (even adversarially) varying exogenous start states** $s_{t, 0}$ observed at episode start. However, if start states are **endogenous** (non-resetting: $s_{t+1, 0} = s_{t, H}$), horizon-$H$ optimistic planning can enter an absorbing trap on episode $0$ and suffer linear regret $N$ (`endogenous_start_linear_regret`).

---

## 2. Exact (0-Scale) Eluder Dimension and Vector-Valued Linear Dynamics

### 2.1 Definition (`MDPTheory.lean`, Section 1)
Let $\mathcal{Z}$ be an input space, $\mathcal{Y}$ an arbitrary output type (no metric required), and $\mathcal{F} \subseteq (\mathcal{Z} \to \mathcal{Y})$ a class of deterministic functions.
- $z \in \mathcal{Z}$ is **0-dependent** on $D \subseteq \mathcal{Z}$ w.r.t. $\mathcal{F}$ (`EluderDependent F D z`) if every $f_1, f_2 \in \mathcal{F}$ agreeing on $D$ also satisfy $f_1(z) = f_2(z)$.
- $z$ is **0-independent** of $D$ (`EluderIndependent F D z`) if there exist $f_1, f_2 \in \mathcal{F}$ agreeing on $D$ with $f_1(z) \neq f_2(z)$.
- A finite sequence $z_0, \dots, z_{k-1}$ is a **0-independent (eluder) sequence** (`IsEluderSeq F z`) if each $z_i$ is 0-independent of $\{z_j : j < i\}$.
- We write $\dim_E^0(\mathcal{F}) \le d$ (`EluderDimLe F d`) if every 0-independent sequence has length $k \le d$ (equivalently, no 0-independent sequence of length $d + 1$ exists, `eluderDimLe_iff_no_succ`).

This is the exact ($\varepsilon = 0$) deterministic specialization of Russo & Van Roy's (2013) eluder dimension, matching Wen & Van Roy (2013, 2017). Note that for linear classes, $\varepsilon$-eluder dimension grows as $O(d \log(1/\varepsilon)) \to \infty$ as $\varepsilon \to 0^+$, whereas exact 0-eluder dimension is sharply bounded by $d$.

### 2.2 Vector-Valued Linear Dynamics and Structural Bounds (All Machine-Checked)
1. **Vector-valued linear dynamics with optional known drift (`eluderDimLe_linear_affine`, `eluderDimLe_linear`):**
   Let $\mathbb{K}$ be any field, $E$ a finite-dimensional $\mathbb{K}$-vector space with $d = \mathrm{finrank}_\mathbb{K}(E)$, $V$ **any** $\mathbb{K}$-vector space (arbitrary dimension, not even required to be finite-dimensional), $\phi : \mathcal{Z} \to E$, and $f_0 : \mathcal{Z} \to V$ any known baseline drift (e.g., $f_0 = 0$ for $s' = W \phi(s, a)$, or $f_0(s, a) = s$ for residual dynamics $s' = s + W \phi(s, a)$). Then
   $$\mathcal{F}_{\text{lin}} = \{z \mapsto f_0(z) + W(\phi(z)) : W \in \mathrm{Hom}_\mathbb{K}(E, V)\} \implies \dim_E^0(\mathcal{F}_{\text{lin}}) \le d.$$
   **Why the bound is $d$, independent of $m = \dim(V)$:** If $W_1, W_2 : E \to_\mathbb{K} V$ agree on $\{\phi(z_j) : j < i\}$ and disagree at $\phi(z_i)$, then $\mathrm{span}_\mathbb{K}\{\phi(z_j) : j < i\} \subseteq \ker(W_1 - W_2)$ while $\phi(z_i) \notin \ker(W_1 - W_2)$, so $\phi(z_i) \notin \mathrm{span}_\mathbb{K}\{\phi(z_j) : j < i\}$. By `linearIndependent_of_not_mem_span`, $\{\phi(z_0), \dots, \phi(z_{k-1})\}$ is linearly independent in $E$, giving $k \le \mathrm{finrank}_\mathbb{K}(E) = d$. Observing the full next-state vector $s' \in \mathbb{R}^m$ simultaneously reveals all $m$ rows of $W$ along the **same** feature direction $\phi(s, a)$, so state dimension $m$ never enters!
2. **Contrast — separate features per state coordinate (`eluderDimLe_pi`, `eluderDimLe_prod`):**
   If $s'_j = f_j(s, a)$ with $f_j \in \mathcal{F}_j$ ($\dim_E^0(\mathcal{F}_j) \le d_j$) for $j \in \iota$ finite (e.g., each state coordinate has its own feature map $\phi_j : S \times A \to \mathbb{R}^{d_j}$), then $\dim_E^0(\prod_j \mathcal{F}_j) \le \sum_j d_j$.
3. **Additional closed-form classes:**
   - *Subset monotonicity (`EluderDimLe.mono`):* Restricting $W$ to a compact prior support $\mathcal{W}_0$ never increases $\dim_E^0$.
   - *Injective post-composition (`eluderDimLe_comp_injective`):* Known invertible nonlinear links $s' = g(W \phi(s, a))$ retain $\dim_E^0 \le d$.
   - *Finite domain / tabular MDPs (`eluderDimLe_finite_domain`):* $\dim_E^0(\mathcal{F}) \le |S \times A|$.
   - *Finite model class (`eluderDimLe_finite_class`):* If $|\mathcal{F}| = M$, then $\dim_E^0(\mathcal{F}) \le M - 1$ (sharp on needle-in-a-haystack indicators).

---

## 3. MDP Optimistic Planning: Core Proof and Subtleties

### 3.1 Setup (`MDPTheory.lean`, Sections 2–3)
We consider deterministic dynamics $f^* \in \mathcal{F} \subseteq (S \times A \to S)$ with $\dim_E^0(\mathcal{F}) \le d$, horizon $H \in \mathbb{N}$, arbitrary sequence of exogenous start states $s_0 : \mathbb{N} \to S$, and **any** known trajectory return functional $R : (S^{H+1}) \times A^H \to \mathbb{R}$ (not even restricted to additive step rewards — path-dependent or terminal-state rewards work identically). Let $\mathrm{Pol} \subseteq (\mathrm{Fin}\, H \to S \to A)$ be any deterministic policy class containing all open-loop action sequences `openLoop a` (covering both open-loop optimistic planning $\mathrm{Pol} = \mathrm{range}(\mathrm{openLoop})$ and closed-loop deterministic optimistic planning $\mathrm{Pol} = \mathrm{univ}$).

At episode $t$, let $\mathcal{D}_{t-1}$ (`observedBefore`) be the set of all $(s, a)$ visited in episodes $0, \dots, t-1$, and $\mathcal{F}_t = \{f \in \mathcal{F} : \forall z \in \mathcal{D}_{t-1},\; f(z) = f^*(z)\}$ (`consistentModels`). Under **$\varepsilon_t$-optimistic planning** ($\varepsilon_t \ge 0$), the agent selects $(\hat{f}_t, \pi_t) \in \mathcal{F}_t \times \mathrm{Pol}$ such that
$$\forall f \in \mathcal{F}_t,\; \forall p \in \mathrm{Pol},\qquad J(f, p, s_0(t)) \le J(\hat{f}_t, \pi_t, s_0(t)) + \varepsilon_t.$$
Setting $\varepsilon_t = 0$ recovers exact optimistic planning.

### 3.2 First Divergence and Midway Span-Exit
Let $\tau_t$ be the realized trajectory under $(f^*, \pi_t, s_0(t))$ and $\hat{\tau}_t$ the predicted trajectory under $(\hat{f}_t, \pi_t, s_0(t))$.

- **First Divergence Lemma (`exists_first_divergence`):** If $\tau_t \neq \hat{\tau}_t$, let $h^*$ be the **least** index $h \in \{0, \dots, H-1\}$ with $f^*(s_h, a_h) \neq \hat{f}_t(s_h, a_h)$. By induction on $k \le h^*$, $(s_k, a_k) = (\hat{s}_k, \hat{a}_k)$ (using determinism of $\pi_t$ at each step). Thus, at $h^*$, both trajectories visit the **exact same** pair $z^* = (s_{h^*}, a_{h^*})$ — which IS actually visited and observed during episode $t$ — yet $f^*(z^*) \neq \hat{f}_t(z^*)$.
- **Does leaving the known span midway still add a dimension? YES — in both senses:**
  1. *Realized divergence (`finrank_lt_of_divergence`):* For linear dynamics $s' = W \phi(s, a)$, if $W^*$ and $\hat{W}_t$ agree on $U_{t-1}$ and the trajectories diverge at any step (including midway), the first divergence step $h^*$ satisfies $\phi(s_{h^*}, a_{h^*}) \notin U_{t-1}$, strictly increasing $\mathrm{finrank}_\mathbb{K}(U_t) > \mathrm{finrank}_\mathbb{K}(U_{t-1})$, regardless of where the trajectory wanders after step $h^*$.
  2. *Predicted midway span-exit (`finrank_lt_of_predicted_span_exit`):* Even if one inspects the **predicted** trajectory $\hat{\tau}_t$ under $\hat{W}_t$ and finds that it leaves $U_{t-1}$ at some step $h_1$ (midway), let $h_0$ be its **first** step outside $U_{t-1}$. On all steps $k < h_0$, $\phi(\hat{s}_k, \hat{a}_k) \in U_{t-1}$, so $W^*$ and $\hat{W}_t$ agree up to $h_0$ and the realized trajectory $\tau_t$ **still reaches** $(\hat{s}_{h_0}, \hat{a}_{h_0})$ at step $h_0$, adding a dimension to $U_t$!

### 3.3 Suboptimal Episode Count and Regret Bounds (Machine-Checked)
- **Theorem (`card_suboptimal_episodes_le`):** If $\mathrm{regret}_t := V^*(f^*, s_0(t)) - J(f^*, \pi_t, s_0(t)) > \varepsilon_t$, then $\tau_t \neq \hat{\tau}_t$ (otherwise $J(f^*, \pi_t) = J(\hat{f}_t, \pi_t) \ge V^*(f^*, s_0(t)) - \varepsilon_t$ since $f^* \in \mathcal{F}_t$). Extracting the first divergence pair $z_i$ from each episode $t_0 < \dots < t_{k-1}$ in $\{t < N : \mathrm{regret}_t > \varepsilon_t\}$ produces a 0-independent sequence for $\mathcal{F}$ (since $z_j$ was observed in episode $t_j < t_i$, so $f^*$ and $\hat{f}_{t_i}$ agree on $\{z_0, \dots, z_{i-1}\}$ and disagree on $z_i$). Hence $k \le d$ for **every** $N$ and **every** $H$.
- **Theorem (`total_regret_le`, `total_regret_exact_le`, `linear_mdp_suboptimal_and_regret`):** If single-episode regret is bounded by $\Delta \ge 0$, then for every $N$ and $H$:
  $$\sum_{t=0}^{N-1} \mathrm{regret}_t \le d \cdot \Delta + \sum_{t=0}^{N-1} \varepsilon_t.$$
  - For **exact maximizers** ($\varepsilon_t = 0$): at most $d$ strictly suboptimal episodes and total regret $\le d \cdot \Delta$.
  - For **geometric near-maximizers** ($\varepsilon_t = \delta \cdot 2^{-(t+1)}$, `sum_geom_tol_le`): total regret $\le d \cdot \Delta + \delta$ for every $N$ and $H$, requiring **zero** compactness or attainment assumptions.
- **Note on variable-length episodes (paper proof):** If episodes terminate early upon reaching a known set of terminal states $\mathcal{S}_{\text{term}}$, the first divergence step $h^*$ between $\tau_t$ and $\hat{\tau}_t$ (if returns differ) occurs before either trajectory terminates, so $(s_{h^*}, a_{h^*})$ is still observed and the bound $d$ still holds.

---

## 4. Existence of Maximizers vs. Near-Maximizers (`MDPTheory.lean` §4, `Counterexamples.lean` §1)

1. **Non-existence without compactness (`unconstrained_mdp_no_maximizer`):**
   With unconstrained $W \in \mathbb{R}$, $d = 1$, $|A| = 1$, $H = 2$, $\phi \equiv 1$, $s_0 = 0$, and smooth bounded known reward $r(s) = 1 - (1 + s^2)^{-1} \in [0, 1)$, episode return $R(W) = 1 - (1 + W^2)^{-1}$ is strictly beaten by $W' = |W| + 1$ for every $W \in \mathbb{R}$. No exact optimistic maximizer exists.
2. **Near-maximizers always exist (`exists_near_optimistic_pair`):**
   Whenever $R$ is bounded above, $A$ is nonempty, and $f^* \in \mathcal{F}$ (so $\mathcal{F}_t \neq \emptyset$), an $\varepsilon_t$-maximizer exists for every $\varepsilon_t > 0$ with **no** topological or compactness assumptions. Using $\varepsilon_t = \delta / 2^{t+1}$ yields constant regret $\le d \cdot \Delta + \delta$ uniformly in $N$ and $H$.
3. **Compactness guarantees exact maximizers (`exists_exact_optimistic_plan`, `exists_exact_optimistic_plan_linear`):**
   If $S$ is Hausdorff (`T2Space`), $\mathcal{W}_0 \subseteq (E \to_L S)$ is compact with $W^* \in \mathcal{W}_0$, $A$ is compact and nonempty, $\phi : S \times A \to E$ is continuous, and $R$ is continuous, then:
   - Each observation constraint $\{W : W \phi(s, a) = s'\}$ is closed in $(E \to_L S)$ (using joint continuity of operator application `isBoundedBilinearMap_apply.continuous`), so the consistent set $\mathcal{C}_t \subseteq \mathcal{W}_0$ is compact and nonempty.
   - The $H$-step open-loop rollout map $(W, \vec{a}) \mapsto J(W, \vec{a}, s_0)$ is continuous on the compact product $\mathcal{C}_t \times A^H$ (Tychonoff `Pi.compactSpace`).
   - By Weierstrass's extreme value theorem (`IsCompact.exists_isMaxOn`), an exact maximizing pair $(\hat{W}_t, \vec{a}_t)$ exists at every episode.

---

## 5. Unknown Linear (and Finite-Eluder) Rewards (`MDPTheory.lean` §5)

Suppose now both dynamics $f^* \in \mathcal{F}_T$ ($\dim_E^0(\mathcal{F}_T) \le d_T$) and rewards are unknown. Three regimes arise:

1. **Per-step reward observation, separate features (`card_suboptimal_unknown_step_reward_le`):**
   Observing $(s_h, a_h, s_{h+1}, r_h)$ with $r^* \in \mathcal{F}_r$ ($\dim_E^0(\mathcal{F}_r) \le d_r$), the joint map $z \mapsto (f(z), r(z))$ lies in $\mathcal{F}_T \times \mathcal{F}_r$, which has $\dim_E^0 \le d_T + d_r$ (`eluderDimLe_prod`). Any episode with regret $> \varepsilon_t$ either diverges in dynamics at some step $h^*$ or follows the same trajectory yet disagrees in step reward at some step $h$; either way $(f^*, r^*)$ and $(\hat{f}_t, \hat{r}_t)$ disagree at an observed $(s_h, a_h)$. Thus at most **$d_T + d_r$** episodes have regret $> \varepsilon_t$. For linear $s' = W \phi(s, a)$ ($\phi \in E_T$) and $r = \theta \psi(s, a)$ ($\psi \in E_r$), this gives **$d_T + d_r = \mathrm{finrank}(E_T) + \mathrm{finrank}(E_r)$**.

2. **Per-step reward observation, shared features $\psi = \phi$ (`linear_unknown_step_reward_shared`):**
   When $s' = W \phi(s, a)$ and $r = \theta \phi(s, a)$ share the **same** feature map $\phi : V \times A \to E$, the joint map $(s', r) = (W, \theta)\phi(s, a)$ is a single linear map $E \to_\mathbb{R} (V \times \mathbb{R})$. Hence the bound remains **$d = \mathrm{finrank}(E)$** (NOT $2d$!).

3. **Episode-end-only (trajectory-sum) reward feedback (`card_suboptimal_unknown_traj_reward_le`, `eluderDimLe_linear_traj_sum`):**
   Suppose the agent observes transitions $(s_h, a_h, s_{h+1})$ per step, but ONLY observes the total return $R^*(\tau_t) = \sum_{h=0}^{H-1} \theta^* \psi(s_h, a_h) = \theta^*\!\left(\sum_{h=0}^{H-1} \psi(s_h, a_h)\right)$ at the end of episode $t$. Partitioning suboptimal episodes into $I_T$ (trajectory diverged $\implies |I_T| \le d_T$) and $I_R$ (trajectory matched predicted $\hat{\tau}_t$, so $\tau_t$ is 0-independent of past trajectories w.r.t. $\mathcal{F}_R \implies |I_R| \le d_R$) yields at most **$d_T + d_R$** suboptimal episodes. Because linear summed returns factor linearly through $\Psi(\tau) = \sum_h \psi(s_h, a_h) \in E_r$, $\dim_E^0(\mathcal{F}_R) \le d_r$, preserving the **$d_T + d_r$** bound even with bandit-style episode-end reward feedback.

4. **Bounded vs. unconstrained $\Theta$ (paper proof):**
   Unlike known bounded reward, unconstrained linear reward $\theta \in \mathbb{R}^{d_r}$ produces $+\infty$ optimistic value on any unspanned reward feature (`unconstrained_bandit_unbounded_optimistic`). Two remedies exist:
   - *Bounded class $\Theta_0$:* Restrict $\theta \in \Theta_0$ with uniformly bounded returns (so `exists_near_optimistic_pair` or compactness applies directly, giving $(d_T + d_r)\Delta + \delta$).
   - *Unconstrained $\Theta = \mathbb{R}^{d_r}$ via explore-unspanned-first (paper proof):* At episode $t$, if there exists a consistent $W$ and plan $\vec{a}$ whose predicted trajectory $\hat{\tau}$ visits some $\phi(\hat{s}_h, \hat{a}_h) \notin U_{t-1}^T$ or $\psi(\hat{s}_h, \hat{a}_h) \notin U_{t-1}^r$ (or $\Psi(\hat{\tau}) \notin U_{t-1}^R$), execute $\vec{a}$. Either $\tau_t \neq \hat{\tau}$ (first divergence adds a dimension to $U^T$) or $\tau_t = \hat{\tau}$ (the unspanned feature is visited, adding a dimension to $U^T$ or $U^r$). Otherwise every plan's trajectory lies inside $U_{t-1}^T$ and $U_{t-1}^r$, so every consistent $(W, \theta)$ predicts exact true returns for every plan, giving zero (or $\varepsilon_t$) regret thereafter. Thus at most $d_T + d_r$ episodes are suboptimal even for unconstrained $\Theta = \mathbb{R}^{d_r}$, with total regret $\le (d_T + d_r) \Delta(W^*, \theta^*)$.

---

## 6. BAMDP Additive Bound and Fixed vs. Varying Start States (`MDPTheory.lean` §6, `Counterexamples.lean` §5)

### 6.1 Causal Intra-Episode Adaptive Policies
We formalize a fully general causal history-dependent policy `AdaptivePolicy S A H`, which at episode $t$ and step $h$ observes **all** past episodes' transitions and the **current** episode's partial state trajectory $[s_0, \dots, s_h]$, and chooses $a_h$ (allowing full intra-episode belief updates!).

- **Pointwise clairvoyant upper bound (`adaptiveTotalReturn_le_sum_optimal`):** For any fixed deterministic world $f$, whatever sequence of actions an intra-episode adaptive policy $\pi$ ends up playing in episode $t$ produces the exact same trajectory as that open-loop action sequence (`adaptiveState_eq_openLoop`), so its return is pointwise $\le V^*(f, s_0(t))$. Even randomized adaptive policies (`randomized_policy_bound_measure`, modeled as probability mixtures over deterministic `AdaptivePolicy`s) obey the same bound after averaging over random seeds.
- **Explicit non-anticipating optimistic policy (`nearOptimisticPolicy`):** Defined purely from `(F, R, ε, past, s₀)` with **zero** access to $f^*$, packaged directly as an `AdaptivePolicy S A H`.

### 6.2 BAMDP Additive Bounds (Machine-Checked)
- **Finite-support prior, near-maximizers (`bamdp_additive_bound_finite`):** For any finite prior $(w_i, f_i)$ supported on $\mathcal{F}$ ($\dim_E^0(\mathcal{F}) \le d$), any exogenous start-state process $s_0(i, t)$, any $N, H$, and any $\delta > 0$:
  $$V^*_N \le \sum_i w_i \sum_{t=0}^{N-1} V^*(f_i, s_0(i, t)), \qquad V^*_N - V_N(\pi^{\text{opt}}_\delta) \le d \cdot \Delta + \delta.$$
  For fixed start $s_{\text{init}}$, the upper bound simplifies to $V^*_N \le N \cdot \mathbb{E}[V^*(f, s_{\text{init}})]$ (`bamdp_fixed_start_upper_bound`).
- **Finite-support prior, exact maximizers (`bamdp_additive_bound_finite_exact`):** Under attainment (e.g., compactness of $\mathcal{W}_0$ and $A$ from Section 4), setting $\varepsilon_t = 0$ removes the $+\delta$:
  $$V^*_N - V_N(\pi^{\text{opt}}_0) \le d \cdot \Delta.$$
- **General probability measure (`bamdp_additive_bound_measure`):** For any probability measure $\mu$ on $(\Omega, \mathcal{F}_\Omega)$ (including continuous priors) and any causal adaptive policy $\pi$ with integrable returns,
  $$\mathbb{E}_\mu[R_N(\pi)] - \mathbb{E}_\mu[R_N(\pi^{\text{opt}}_\delta)] \le d \cdot \Delta + \delta.$$

### 6.3 Fixed vs. Varying Start States
- **Exogenous varying start states:** Whether $s_0(t)$ is fixed, i.i.d. $\sim \mu_0$, non-stationary, adversarially chosen before episode $t$, or jointly distributed with $f^*$ (as long as the agent's actions do not alter future episodes' start states and $s_0(t)$ is observed before planning episode $t$), **nothing changes**: at most $d$ suboptimal episodes and BAMDP gap $\le d \cdot \Delta$ (or $+\delta$).
- **Endogenous (non-resetting) start states break constant regret (`endogenous_start_linear_regret`):** If $s_{t+1, 0} = s_{t, H}$, a single exploratory action at $t = 0$ can transition into an absorbing low-reward trap state, causing horizon-$H$ episodic planning to achieve total return $0$ versus $N$ for the safe policy — regret $\Omega(N)$.

---

## 7. What Changes for a Value-Based Version That Never Learns a Model?

We formalize Wen & Van Roy's (2013, 2017) **Optimistic Constraint Propagation (OCP)** in `MDPTheory.lean` Section 7 (`ocp_card_suboptimal_le`, `ocp_total_regret_le`) and compare it directly against our model-based theorem.

### 7.1 How Value-Based OCP Works (Machine-Checked)
Assume finite nonempty $A$, unknown deterministic $(f^*, r^*)$, and stage-indexed value function classes $\mathcal{Q}_h \subseteq (S \times A \to \mathbb{R})$ ($h \in \mathrm{Fin}\, H$) satisfying **exact realizability** $Q^*_h \in \mathcal{Q}_h$, upper boundedness, and $\dim_E^0(\mathcal{Q}_h) \le d_h$.
- Maintain equality constraint lists $D_{t, h}$ of pairs $(z, y)$, consistent sets $\mathcal{Q}_{t, h} = \{Q \in \mathcal{Q}_h : \forall (z, y) \in D_{t, h},\; Q(z) = y\}$, pointwise upper envelopes $\bar{Q}_{t, h}(z) = \sup_{Q \in \mathcal{Q}_{t, h}} Q(z)$ and $\bar{V}_{t, h}(s) = \max_{a \in A} \bar{Q}_{t, h}(s, a)$ ($\bar{V}_{t, H} \equiv 0$).
- Execute the 1-step greedy policy $a_h \in \arg\max_a \bar{Q}_{t, h}(s_h, a)$ — **no model and no multi-step planning!**
- At episode end, let $h^*$ be the **largest** $h < H$ with $\bar{Q}_{t, h}(s_h, a_h) > r_h + \bar{V}_{t, h+1}(s_{h+1})$.
  - If no such $h$ exists, telescoping gives $V^*_0(s_0) \le \bar{V}_{t, 0}(s_0) \le \sum_{h=0}^{H-1} r_h$ (zero regret!).
  - If $h^*$ exists, telescoping on $k > h^*$ sandwiches $\bar{V}_{t, h^*+1}(s_{h^*+1}) \le \sum_{k=h^*+1}^{H-1} r_k \le V^*_{h^*+1}(s_{h^*+1}) \le \bar{V}_{t, h^*+1}(s_{h^*+1})$, proving **exact equality** $Q^*_{h^*}(s_{h^*}, a_{h^*}) = \sum_{k=h^*}^{H-1} r_k$! Moreover $\bar{Q}_{t, h^*}(s_{h^*}, a_{h^*}) > Q^*_{h^*}(s_{h^*}, a_{h^*})$, so $(s_{h^*}, a_{h^*})$ is **0-independent** of $D_{t, h^*}$ w.r.t. $\mathcal{Q}_{h^*}$. Appending $((s_{h^*}, a_{h^*}), \sum_{k=h^*}^{H-1} r_k)$ preserves $Q^*_{h^*} \in \mathcal{Q}_{t+1, h^*}$ and can happen at most $d_{h^*}$ times at stage $h^*$.
- **Result (`ocp_card_suboptimal_le`, `ocp_total_regret_le`):** At most $\sum_{h=0}^{H-1} d_h$ suboptimal episodes (total regret $\le (\sum_h d_h)\Delta$) for every $N$ and any varying exogenous start states $s_0$.

### 7.2 Six Concrete Structural Changes (Model-Based vs. Value-Based)

| Aspect | Model-Based Optimistic Planning | Value-Based OCP (Never Learns a Model) |
|---|---|---|
| **1. Realizability requirement** | Dynamics $f^* \in \mathcal{F}_T$ (and $r^*$ known or in $\mathcal{F}_r$). **Zero assumptions on $Q^*$ or return landscape.** | Optimal value functions $Q^*_h \in \mathcal{Q}_h$ must be **realizable** for every $h$. Linear dynamics does **not** imply linear $Q^*$: `linear_dynamics_nonlinear_QStar` exhibits a 1D linear MDP ($d=1$) with linear rewards where $Q^*_0(s, a) = |\phi(s, a)|$ is nonlinear! Conversely, when dynamics are high-dimensional but $Q^*_h$ is low-dimensional, value-based wins. |
| **2. Horizon $H$ dependence** | **$d$ (completely independent of $H$)** because stationary dynamics $W$ is shared across all $H$ steps. | **$\sum_{h=0}^{H-1} d_h = H \cdot d_Q$ (linear in $H$)** because $Q^*_h$ is inherently non-stationary in remaining horizon $H - h$ (tight when stages have independent parameters). |
| **3. Planning / computation** | Requires joint non-convex $H$-step optimistic planning $\sup_{W \in \mathcal{W}_t, \vec{a} \in A^H} J(W, \vec{a}, s_0)$ (intractable in general). | **1-step greedy** $a_h \in \arg\max_a \bar{Q}_{t, h}(s_h, a)$ — no multi-step lookahead; tractable convex optimization for linear $\mathcal{Q}_h$ with ellipsoidal bounds and finite $A$. |
| **4. Sensitivity to $\varepsilon > 0$ (near-maximizers & misspecification)** | **Robust to near-maximizers:** summable $\varepsilon_t$ adds only $+\sum \varepsilon_t$ without ever invalidating consistency of $W^*$. | **Fragile to $\varepsilon > 0$:** OCP's exact equality $Q^*_{h^*}(s_{h^*}, a_{h^*}) = \sum_{k \ge h^*} r_k$ breaks if greedy actions have $\varepsilon > 0$ slack or $Q^*_h$ is only $\varepsilon$-approximated by $\mathcal{Q}_h$ (exact equality can falsely eliminate $Q^*$). Indeed, Du et al. (ICLR 2020) proved **exponential** lower bounds in $\min(d, H)$ even in deterministic MDPs under approximate linear $Q^*$ realizability without Bellman completeness! (Joint Bellman-consistent optimization instead depends on the Bellman-residual eluder dimension $\sum_h \dim_E^0(\mathcal{B}_h(\mathcal{Q}))$, cf. Jin et al. 2021.) |
| **5. Reward feedback** | Needs known reward (or separate reward class, costing $+d_r$); works even with **episode-end-only** trajectory-sum feedback. | Handles **unknown** reward automatically inside $Q^*_h$, but **requires per-step rewards $r_h$** to evaluate $\bar{Q}_{t, h} > r_h + \bar{V}_{t, h+1}$ and tail sums $\sum_{k \ge h^*} r_k$. |
| **6. Reward transfer & infinite horizon** | Learned $W$ transfers with 0 extra exploration to any new reward function; works for arbitrary horizon $H$. | $Q^*_h$ is tied to one reward function; finite-horizon terminal anchor $V^*_H = 0$ does not directly extend to infinite-horizon discounted MDPs without Bellman completeness. |

---

## 8. Paper Proof: Corrected Sharp Bounds for Thompson Sampling

In the noiseless linear bandit setting $R_\theta(x) = \langle \theta, \phi(x) \rangle$ with $\theta \sim P$, let $\theta'_t \sim P(\cdot \mid \mathcal{H}_t)$ be the posterior sample at episode $t$, $x_t \in \arg\max_x R_{\theta'_t}(x)$, and $E_t = \{\phi(x_t) \notin \mathrm{span}(\phi(x_0), \dots, \phi(x_{t-1}))\}$. Conditioned on $\mathcal{H}_t$, $\theta$ and $\theta'_t$ are identically distributed and both lie in the consistent set a.s., so:
$$\mathbb{E}\!\left[\max_x R_\theta(x) - R_\theta(x_t) \;\middle|\; \mathcal{H}_t\right] = \mathbb{E}\!\left[R_{\theta'_t}(x_t) - R_\theta(x_t) \;\middle|\; \mathcal{H}_t\right] = \mathbb{E}\!\left[(R_{\theta'_t}(x_t) - R_\theta(x_t))\,\mathbf{1}_{E_t} \;\middle|\; \mathcal{H}_t\right].$$
- **Global range $\Delta_{\text{global}} = \sup_{\theta, x} R_\theta(x) - \inf_{\theta, x} R_\theta(x)$:** Pointwise $R_{\theta'_t}(x_t) - R_\theta(x_t) \le \Delta_{\text{global}}$, so summing over $t < N$ gives $\mathbb{E}[\mathrm{Regret}_N] \le \Delta_{\text{global}} \cdot \mathbb{E}[\sum_{t < N} \mathbf{1}_{E_t}] \le d \cdot \Delta_{\text{global}}$.
- **Per-world range $\Delta_{\text{world}} = \sup_\theta (\max_x R_\theta(x) - \min_x R_\theta(x))$:**
  We split on whether $0 \in \phi(X)$:
  1. *Case $0 \in \phi(X)$:* Pick $x_{\text{ref}} \in X$ with $\phi(x_{\text{ref}}) = 0$. Then $R_{\theta'_t}(x_{\text{ref}}) = 0 = R_\theta(x_{\text{ref}})$ for **every** $t \ge 0$, so
     $$R_{\theta'_t}(x_t) - R_\theta(x_t) = \big(R_{\theta'_t}(x_t) - R_{\theta'_t}(x_{\text{ref}})\big) + \big(R_\theta(x_{\text{ref}}) - R_\theta(x_t)\big) \le 2 \Delta_{\text{world}}.$$
     Summing over $t < N$ gives $\mathbb{E}[\mathrm{Regret}_N] \le 2 \Delta_{\text{world}} \cdot \mathbb{E}[\sum_{t < N} \mathbf{1}_{E_t}] \le 2 d \cdot \Delta_{\text{world}}$.
  2. *Case $0 \notin \phi(X)$:* At $t = 0$, the actual episode-0 regret satisfies $\max_x R_\theta(x) - R_\theta(x_0) \le \Delta_{\text{world}}$, and because $\phi(x_0) \neq 0$, episode $0$ **always** increases the span by $1$ ($\mathbf{1}_{E_0} = 1$), leaving at most $d - 1$ span-increasing episodes for $t \ge 1$. For every $t \ge 1$, $x_0$ has already been observed, so $R_{\theta'_t}(x_0) = R_\theta(x_0)$ a.s., giving $R_{\theta'_t}(x_t) - R_\theta(x_t) \le 2 \Delta_{\text{world}}$ on $E_t$. Summing yields $\mathbb{E}[\mathrm{Regret}_N] \le \Delta_{\text{world}} + (d - 1) \cdot 2 \Delta_{\text{world}} = (2d - 1)\Delta_{\text{world}} \le 2 d \cdot \Delta_{\text{world}}$.
  - **Therefore, in all cases, $\mathbb{E}[\mathrm{Regret}_N] \le 2 d \cdot \Delta_{\text{world}}$** (for $d \ge 1$), and our machine-checked counterexample (`thompson_approaches_two_d_Delta_world`) proves the factor $2$ is **sharp**.

---

## 9. Related Literature
- **Russo & Van Roy (2013),** *"Eluder Dimension and the Sample Complexity of Optimistic Exploration,"* NeurIPS 2013: introduced $\varepsilon$-eluder dimension for bandits/general function classes and analyzed optimism and posterior sampling.
- **Wen & Van Roy (2013, 2017),** *"Efficient Exploration and Value Function Generalization in Deterministic Systems,"* NeurIPS 2013 / *Mathematics of Operations Research* 42(3):762–782 (2017): introduced Optimistic Constraint Propagation (OCP) and proved the exact $\dim_E^0(\mathcal{Q})$ suboptimal-episode bound for value-based deterministic RL.
- **Du, Kakade, Wang, & Yang (2020),** *"Is a Good Representation Sufficient for Sample Efficient Reinforcement Learning?"* ICLR 2020: proved exponential lower bounds under $\varepsilon$-approximate linear $Q^*$ realizability even in deterministic MDPs, sharply explaining why value-based OCP's exactness does not survive $\varepsilon > 0$ without Bellman completeness.
- **Jin, Liu, & Miryoosefi (2021),** *"Bellman Eluder Dimension: New Rich Classes of RL Problems, and Sample-Efficient Algorithms,"* NeurIPS 2021: generalized eluder dimension to Bellman residuals for stochastic MDPs.
