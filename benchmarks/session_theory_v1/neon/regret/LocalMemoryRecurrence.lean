import MemoryCompression

/-!
# Local-Memory Recurrence: Mixed vs Unmixed SNR, Decoupling Premises, and 1-Step TD Blindness

Formalizes the three recurrence questions raised after item 32 (closing global-weight `κ` taught
by act noise): when `N` places or learning events pass from unknown to known in a life and share
a local worth function over `κ_local`:

## Main Results

1. **Part (a) — Mixed vs Unmixed Sample-Size Scaling (`E_indep_U_local_var`, `E_indep_U_mixed_var`,
   `local_snr_eq_N_mul_single`, `mixed_snr_le_noise_cap`, `mixed_snr_le_cross_signal_cap`,
   `mixed_snr_le_single_of_kurtosis`, `general_mix_ols_mse`, `partial_mix_ols_mse`,
   `causal_later_ols_mse`, `mixed_ols_mse_eq_single`, `local_ols_mse_eq_div_N`):**
   With `N` independent local learning events (`s_i` signal variance `v_s`, `η_i` noise variance
   `v_n`, fourth moment `m_4`), scoring `s_i` by `ContrastScore` `2 s_i Y - s_i²`:
   - **Unmixed (local credit `Y_i = s_i + η_i`):** `E[U_local] = N v_s`,
     `Var(U_local) = N ((m_4 - v_s²) + 4 v_s v_n)`, so **`SNR_local(N) = N · SNR_local(1)`**
     and fixed-Gram correlation-estimator noise-MSE is **`d v_n / N`** — required lives fall by **`N`**
     (enabled by sharing `d` parameters across `N` places rather than `N d` separate parameters).
   - **Mixed later pay (`Y_tot = ∑_j (s_j + η_j)`):** `E[U_mixed] = N v_s`,
     `Var(U_mixed) = N (m_4 - v_s²) + 8 N(N - 1) v_s² + 4 N² v_s v_n`, so:
     - unconditionally **`SNR_mixed(N) ≤ v_s / (4 v_n)`** (noise ceiling, zero growth in `N`!),
     - unconditionally for `N ≥ 2`, **`SNR_mixed(N) ≤ N / (8 (N - 1))`** (even at `v_n = 0`,
       cross-signal pollution caps SNR at `≤ 1/4 → 1/8` — blocking any growth in `N` even if
       heavy kurtosis `m_4 > 9 v_s²` lets `SNR_mixed(N)` edge slightly above `SNR_local(1)`!),
     - whenever kurtosis `m_4 ≤ 9 v_s²` (e.g. Gaussian `3`, Rademacher `1`),
       **`SNR_mixed(N) ≤ SNR_local(1)`**;
     - fixed-Gram correlation-estimator noise-MSE is **`d v_n`** (exact, independent of `N`!).
   - **Arbitrary mixing (`general_mix_ols_mse`), uniform `M`-place mixing (`partial_mix_ols_mse`),
     and causal later pay (`causal_later_ols_mse`, `j ≥ i`):**
     For arbitrary mixing sets `B i ⊆ Fin N`, noise-MSE is `(∑_i |B i| / N²) d v_n`:
     - uniform `|B i| = M`: **`(M / N) d v_n`** (count falls by `N / M`: `1` at `M = N`, `N` at `M = 1`),
     - **causal later pay (`B i = {j | i ≤ j}`):** **`((N + 1) / (2 N)) d v_n ≥ (1/2) d v_n`** —
       dropping past places cuts required lives by **at most `2×`**, never `N`!

2. **Part (b) — Exact Structural Premise for Shared `κ_local` Across Places & Failure Witnesses:**
   - **Sufficiency (`decoupled_multiplace_additivity`, `decoupled_action_contrast_local`):**
     Under three explicit, falsifiable premises — (1) action-independent place visitation schedule
     (generalizing to `E[M.W (randomVisits) (b s)]` for stochastic action-independent visitation),
     (2) decoupled per-place worlds/beliefs (zero cross-place information spillover), and
     (3) identical local Bayes model `M` across places — full optimal value decomposes additively
     `W_multi L b = ∑ s, M.W (visitCount sched L s) (b s)`, and every action contrast
     `Q_multi L b x - Q_multi L b y` depends ONLY on local `(visitCount sched L s₀, b s₀)` (note:
     local remaining visits `visitCount`, not global `L`) through ONE shared function `M.Q_ctr`.
   - **Failure 1 — Visitation coupling (`visitation_coupling_breaks_local`):** Two 2-place bodies
     with identical local pay (`0`) and identical local likelihood at `false` (back-crawl) differ
     by `(1/2) L R` in learning value at `false` depending on the absorbing destination `true`'s
     pay rate `R` (once you succeed you never return to `false`).
   - **Failure 2 — Cross-place information spillover (`shared_world_breaks_local`):** On a genuine
     2-place shared-world model `W_shared` (`false → true → true …`), observing `ω` at `false`
     leaves lived rows near `true` completely empty yet raises `W_shared L true` from `0` to `L`
     (`+1`/visit), flips the optimal action at `true` (`true` vs `false`), and makes `false`'s own
     action contrast equal `L`.

3. **Part (c) — Local-Memory 1-Step TD Blindness (`local_memory_td_is_myopic`) & Next-Visit Remedy
   (`local_return_backup_recovers_opt`):**
   Even in an **ideal** decoupled 2-place alternating cycle `false → true → false → ...` (where
   `false` is `barrierModel`, `true` pays `0`, and EVERY premise of Part (b) holds):
   - **1-step TD on `Q(s, κ_local(s), a, h) ← r + Q(s', κ'_local(s'), a', h - 1)` is 100% myopic:**
     For **EVERY** critic `V_loc : ℕ → Bool × Belief Bool → ℝ` and **EVERY** horizon `h`,
     `Q_1step V_loc h false b true - Q_1step V_loc h false b false = -1 < 0`, because stepping to
     `s' = true` evaluates `κ'_local(true) = (true, b true)`, which is identical under both actions
     at `false`! Every greedy policy earns `0` forever and loses `(k + 1)/2` linearly — even with
     infinite data, zero noise, and no unlived-way collapse. In item 29's terms, `κ_local` merges
     `(true, b_false = point true)` and `(true, b_false = point false)` at `true`, violating Markov
     closure with `TV = 1` (`local_memory_pushTV_one_at_B`).
     *Continuous-state dwell-time note:* When a continuous trajectory dwells inside a neighborhood
     `N(s)` for `τ_stay` steps before exiting, 1-step TD can propagate learning value *within*
     that single dwell (`≤ τ_stay`), and then severs ALL cross-visit recurrence value at the exit
     boundary `s_exit ∈ N(s) → s_out ∉ N(s)` by the exact same `TV = 1` blindness whenever the
     activation horizon exceeds `τ_stay`.
   - **Next-visit local backup recovers exact optimality (`local_return_backup_recovers_opt`):**
     Backing up to the next visit to the SAME place `s` (evaluating `V_ret` at `(s, b' s)` on
     place-`s` returns only) establishes Bellman-graph / representational sufficiency in the
     decoupled cycle (contrasted against Theorem 3A's universal impossibility for *every* `V_loc`,
     oracle or not) — simultaneously fixing (a)'s `N×` unmixing and (c)'s Bellman severance,
     **only** under Part (b)'s decoupling premise (and still requiring local visit counts `m`,
     which break under visitation coupling `W_steer`, and carry-over to avoid `TwoLooks`
     unlived-way collapse).
-/

open scoped BigOperators
open Finset Classical

set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret
namespace LocalMemoryRecurrence

/-! ## Section 1: Part (a) — Exact Mixed vs Unmixed SNR & OLS MSE across `N` Places -/

section MixedVsLocalSNR

/-- Product expectation on finite product space `ι → A` under i.i.d. weights `p : A → ℝ`. -/
noncomputable def E_prod {ι A : Type*} [Fintype ι] [Fintype A] (p : A → ℝ) (F : (ι → A) → ℝ) : ℝ :=
  ∑ ω : ι → A, (∏ i : ι, p (ω i)) * F ω

/-- Joint product expectation on independent signal (`ι → A`) and noise (`ι → B`) spaces. -/
noncomputable def E_indep {ι A B : Type*} [Fintype ι] [Fintype A] [Fintype B]
    (pA : A → ℝ) (pB : B → ℝ) (F : (ι → A) → (ι → B) → ℝ) : ℝ :=
  ∑ ωA : ι → A, ∑ ωB : ι → B, (∏ i : ι, pA (ωA i)) * (∏ i : ι, pB (ωB i)) * F ωA ωB

lemma E_prod_prod {ι A : Type*} [Fintype ι] [Fintype A]
    (p : A → ℝ) (f : ι → A → ℝ) :
    E_prod p (fun ω => ∏ i : ι, f i (ω i)) = ∏ i : ι, ∑ a : A, p a * f i a := by
  unfold E_prod
  have hmul : ∀ ω : ι → A, (∏ i : ι, p (ω i)) * (∏ i : ι, f i (ω i)) =
      ∏ i : ι, (p (ω i) * f i (ω i)) := fun ω => Finset.prod_mul_distrib.symm
  simp_rw [hmul]
  exact (Fintype.prod_sum (fun i a => p a * f i a)).symm

lemma E_prod_const {ι A : Type*} [Fintype ι] [Fintype A]
    (p : A → ℝ) (hp : ∑ a : A, p a = 1) (c : ℝ) :
    E_prod (ι := ι) p (fun _ => c) = c := by
  have h1 : E_prod (ι := ι) p (fun _ => (1 : ℝ)) = 1 := by
    have := E_prod_prod (ι := ι) (A := A) p (fun _ _ => (1 : ℝ))
    simpa [hp] using this
  unfold E_prod at h1 ⊢
  calc
    ∑ ω : ι → A, (∏ i : ι, p (ω i)) * c = (∑ ω : ι → A, (∏ i : ι, p (ω i)) * 1) * c := by
      rw [sum_mul]; exact sum_congr rfl fun _ _ => by ring
    _ = c := by rw [h1, one_mul]

lemma E_prod_add {ι A : Type*} [Fintype ι] [Fintype A] (p : A → ℝ) (F G : (ι → A) → ℝ) :
    E_prod p (fun ω => F ω + G ω) = E_prod p F + E_prod p G := by
  unfold E_prod; simp_rw [mul_add, sum_add_distrib]

lemma E_prod_sub {ι A : Type*} [Fintype ι] [Fintype A] (p : A → ℝ) (F G : (ι → A) → ℝ) :
    E_prod p (fun ω => F ω - G ω) = E_prod p F - E_prod p G := by
  unfold E_prod; simp_rw [mul_sub, sum_sub_distrib]

lemma E_prod_const_mul {ι A : Type*} [Fintype ι] [Fintype A] (p : A → ℝ) (c : ℝ) (F : (ι → A) → ℝ) :
    E_prod p (fun ω => c * F ω) = c * E_prod p F := by
  unfold E_prod; rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring

lemma E_prod_sum {ι A κ : Type*} [Fintype ι] [Fintype A] (p : A → ℝ) (s : Finset κ)
    (F : κ → (ι → A) → ℝ) :
    E_prod p (fun ω => ∑ k ∈ s, F k ω) = ∑ k ∈ s, E_prod p (F k) := by
  unfold E_prod; simp_rw [mul_sum]; rw [sum_comm]

lemma E_indep_mul {ι A B : Type*} [Fintype ι] [Fintype A] [Fintype B]
    (pA : A → ℝ) (pB : B → ℝ) (F : (ι → A) → ℝ) (G : (ι → B) → ℝ) :
    E_indep pA pB (fun ωA ωB => F ωA * G ωB) = E_prod pA F * E_prod pB G := by
  unfold E_indep E_prod
  rw [sum_mul]
  refine sum_congr rfl fun ωA _ => ?_
  rw [mul_sum]
  refine sum_congr rfl fun ωB _ => by ring

lemma E_indep_add {ι A B : Type*} [Fintype ι] [Fintype A] [Fintype B]
    (pA : A → ℝ) (pB : B → ℝ) (F G : (ι → A) → (ι → B) → ℝ) :
    E_indep pA pB (fun ωA ωB => F ωA ωB + G ωA ωB) =
      E_indep pA pB F + E_indep pA pB G := by
  unfold E_indep
  simp_rw [mul_add, sum_add_distrib]

lemma E_indep_const_mul {ι A B : Type*} [Fintype ι] [Fintype A] [Fintype B]
    (pA : A → ℝ) (pB : B → ℝ) (c : ℝ) (F : (ι → A) → (ι → B) → ℝ) :
    E_indep pA pB (fun ωA ωB => c * F ωA ωB) = c * E_indep pA pB F := by
  unfold E_indep
  rw [mul_sum]
  refine sum_congr rfl fun ωA _ => ?_
  rw [mul_sum]
  exact sum_congr rfl fun ωB _ => by ring

lemma E_indep_sum {ι A B κ : Type*} [Fintype ι] [Fintype A] [Fintype B]
    (pA : A → ℝ) (pB : B → ℝ) (s : Finset κ) (F : κ → (ι → A) → (ι → B) → ℝ) :
    E_indep pA pB (fun ωA ωB => ∑ k ∈ s, F k ωA ωB) = ∑ k ∈ s, E_indep pA pB (F k) := by
  unfold E_indep
  simp_rw [mul_sum]
  calc
    ∑ ωA : ι → A, ∑ ωB : ι → B, ∑ k ∈ s, (∏ i, pA (ωA i)) * (∏ i, pB (ωB i)) * F k ωA ωB
        = ∑ ωA : ι → A, ∑ k ∈ s, ∑ ωB : ι → B, (∏ i, pA (ωA i)) * (∏ i, pB (ωB i)) * F k ωA ωB :=
          sum_congr rfl fun _ _ => sum_comm
    _ = ∑ k ∈ s, ∑ ωA : ι → A, ∑ ωB : ι → B, (∏ i, pA (ωA i)) * (∏ i, pB (ωB i)) * F k ωA ωB :=
          sum_comm

lemma E_prod_coord {ι A : Type*} [Fintype ι] [DecidableEq ι] [Fintype A]
    (p : A → ℝ) (hp : ∑ a : A, p a = 1) (i : ι) (f : A → ℝ) :
    E_prod p (fun ω => f (ω i)) = ∑ a : A, p a * f a := by
  let f' : ι → A → ℝ := fun j a => if j = i then f a else 1
  have hrew : (fun ω : ι → A => f (ω i)) = fun ω => ∏ j : ι, f' j (ω j) := by
    funext ω; simp [f']
  rw [hrew, E_prod_prod p f']
  have hprod : ∏ j : ι, (∑ a : A, p a * f' j a) =
      ∏ j : ι, (if j = i then ∑ a : A, p a * f a else 1) := by
    refine prod_congr rfl fun j _ => ?_
    dsimp only [f']
    split_ifs <;> simp [hp]
  rw [hprod]; simp

lemma E_prod_pair {ι A : Type*} [Fintype ι] [DecidableEq ι] [Fintype A]
    (p : A → ℝ) (hp : ∑ a : A, p a = 1) {i j : ι} (hij : i ≠ j) (f g : A → ℝ) :
    E_prod p (fun ω => f (ω i) * g (ω j)) = (∑ a : A, p a * f a) * (∑ a : A, p a * g a) := by
  let f' : ι → A → ℝ := fun k a => if k = i then f a else if k = j then g a else 1
  have hrew : (fun ω : ι → A => f (ω i) * g (ω j)) = fun ω => ∏ k : ι, f' k (ω k) := by
    funext ω
    rw [← mul_prod_erase univ _ (mem_univ i)]
    have h1 : f' i (ω i) = f (ω i) := by simp [f']
    rw [h1]
    congr 1
    have hj : j ∈ univ.erase i := mem_erase.mpr ⟨hij.symm, mem_univ j⟩
    rw [← mul_prod_erase (univ.erase i) _ hj]
    have h2 : f' j (ω j) = g (ω j) := by simp [f', hij.symm]
    rw [h2]
    have hrest : ∏ k ∈ (univ.erase i).erase j, f' k (ω k) = 1 :=
      prod_eq_one fun k hk => by
        have hkj : k ≠ j := (mem_erase.mp hk).1
        have hki : k ≠ i := (mem_erase.mp (mem_erase.mp hk).2).1
        simp [f', hki, hkj]
    rw [hrest, mul_one]
  rw [hrew, E_prod_prod p f']
  rw [← mul_prod_erase univ _ (mem_univ i)]
  have hj : j ∈ univ.erase i := mem_erase.mpr ⟨hij.symm, mem_univ j⟩
  rw [← mul_prod_erase (univ.erase i) _ hj]
  have h1 : (∑ a : A, p a * f' i a) = ∑ a : A, p a * f a := by simp [f']
  have h2 : (∑ a : A, p a * f' j a) = ∑ a : A, p a * g a := by simp [f', hij.symm]
  have h3 : ∏ k ∈ (univ.erase i).erase j, (∑ a : A, p a * f' k a) = 1 :=
    prod_eq_one fun k hk => by
      have hkj : k ≠ j := (mem_erase.mp hk).1
      have hki : k ≠ i := (mem_erase.mp (mem_erase.mp hk).2).1
      simp [f', hki, hkj, hp]
  rw [h1, h2, h3, mul_one]

/-- Master zero-mean isolation lemma: if `G` does not depend on coordinate `i` and `E[f] = 0`,
    then `E[f(ω_i) * G(ω)] = 0`. -/
lemma E_prod_factor_isolated {ι A : Type*} [Fintype ι] [DecidableEq ι] [Fintype A]
    (p : A → ℝ) (i : ι) (f : A → ℝ) (G : (ι → A) → ℝ)
    (hG : ∀ ω a, G (Function.update ω i a) = G ω)
    (hf : ∑ a : A, p a * f a = 0) :
    E_prod p (fun ω => f (ω i) * G ω) = 0 := by
  unfold E_prod
  have hsum : ∀ ω : ι → A,
      (∏ j : ι, p (ω j)) * (f (ω i) * G ω) =
      (p (ω i) * f (ω i)) * ((∏ j ∈ univ.erase i, p (ω j)) * G ω) := fun ω => by
    rw [← mul_prod_erase univ (fun j => p (ω j)) (mem_univ i)]; ring
  let e : (ι → A) ≃ A × ({j : ι // j ≠ i} → A) :=
    { toFun := fun ω => (ω i, fun j => ω j.1)
      invFun := fun ⟨a, r⟩ j => if h : j = i then a else r ⟨j, h⟩
      left_inv := fun ω => by funext j; by_cases h : j = i <;> simp [h]
      right_inv := fun ⟨a, r⟩ => by
        ext
        · simp
        · rename_i j; simp [j.2] }
  dsimp only
  trans (∑ p_r : A × ({j : ι // j ≠ i} → A),
      (∏ j : ι, p (e.symm p_r j)) * (f (e.symm p_r i) * G (e.symm p_r)))
  · convert (Fintype.sum_equiv e.symm
      (fun p_r => (∏ j : ι, p (e.symm p_r j)) * (f (e.symm p_r i) * G (e.symm p_r)))
      (fun ω => (∏ j : ι, p (ω j)) * (f (ω i) * G ω))
      (fun _ => rfl)).symm
  rw [Fintype.sum_prod_type, sum_comm]
  refine sum_eq_zero fun r _ => ?_
  by_cases hA : Nonempty A
  · obtain ⟨a₀⟩ := hA
    have hconst : ∀ a : A,
        (∏ j : ι, p (e.symm (a, r) j)) * (f (e.symm (a, r) i) * G (e.symm (a, r))) =
        (p a * f a) * ((∏ j ∈ univ.erase i, p (e.symm (a₀, r) j)) * G (e.symm (a₀, r))) := by
      intro a
      rw [hsum]
      have hi : e.symm (a, r) i = a := by simp [e]
      have hupd : e.symm (a, r) = Function.update (e.symm (a₀, r)) i a := by
        funext j; by_cases hj : j = i
        · subst hj; simp [e]
        · simp [e, hj]
      have hprod : ∏ j ∈ univ.erase i, p (e.symm (a, r) j) =
          ∏ j ∈ univ.erase i, p (e.symm (a₀, r) j) :=
        prod_congr rfl fun j hj => by
          have hne : j ≠ i := (mem_erase.mp hj).1
          simp [e, hne]
      rw [hi, hprod, hupd, hG]
    simp_rw [hconst, ← sum_mul, hf, zero_mul]
  · have : IsEmpty A := not_nonempty_iff.mp hA
    simp

lemma E_prod_sum_sq {ι A : Type*} [Fintype ι] [DecidableEq ι] [Fintype A]
    (p : A → ℝ) (hp : ∑ a : A, p a = 1) (f : A → ℝ) (v : ℝ)
    (h0 : ∑ a : A, p a * f a = 0) (hv : ∑ a : A, p a * f a ^ 2 = v)
    (S : Finset ι) :
    E_prod p (fun ω => (∑ i ∈ S, f (ω i)) ^ 2) = (S.card : ℝ) * v := by
  have hexp : ∀ ω : ι → A, (∑ i ∈ S, f (ω i)) ^ 2 =
      ∑ i ∈ S, ∑ j ∈ S, f (ω i) * f (ω j) := fun ω => by
    rw [sq, sum_mul]; exact sum_congr rfl fun i _ => mul_sum S _ _
  simp_rw [hexp]
  rw [E_prod_sum]
  calc
    ∑ i ∈ S, E_prod p (fun ω => ∑ j ∈ S, f (ω i) * f (ω j))
        = ∑ i ∈ S, ∑ j ∈ S, E_prod p (fun ω => f (ω i) * f (ω j)) :=
          sum_congr rfl fun i _ => E_prod_sum p S _
    _ = ∑ i ∈ S, ∑ j ∈ S, (if j = i then v else 0) := by
          refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
          by_cases hji : j = i
          · subst hji
            simp only [↓reduceIte]
            have hsq : (fun ω : ι → A => f (ω j) * f (ω j)) = fun ω => (f (ω j)) ^ 2 := by
              funext ω; ring
            rw [hsq, E_prod_coord p hp j (fun a => f a ^ 2), hv]
          · simp only [hji, ↓reduceIte]
            rw [E_prod_pair p hp (Ne.symm hji) f f, h0, mul_zero]
    _ = ∑ i ∈ S, v := sum_congr rfl fun i hi => by simp [hi]
    _ = (S.card : ℝ) * v := by simp

lemma E_prod_sum_sq_sub_var {ι A : Type*} [Fintype ι] [DecidableEq ι] [Fintype A]
    (p : A → ℝ) (hp : ∑ a : A, p a = 1) (f : A → ℝ) (v m₄ : ℝ)
    (hv : ∑ a : A, p a * f a ^ 2 = v) (hm₄ : ∑ a : A, p a * f a ^ 4 = m₄) :
    E_prod p (fun ω => (∑ i : ι, (f (ω i) ^ 2 - v)) ^ 2) =
      (Fintype.card ι : ℝ) * (m₄ - v ^ 2) := by
  let g : A → ℝ := fun a => f a ^ 2 - v
  have hg0 : ∑ a : A, p a * g a = 0 := by
    simp_rw [g, mul_sub, sum_sub_distrib, hv, ← sum_mul, hp, one_mul, sub_self]
  have hgv : ∑ a : A, p a * g a ^ 2 = m₄ - v ^ 2 := by
    have hrew : ∀ a : A, p a * g a ^ 2 = p a * f a ^ 4 - 2 * v * (p a * f a ^ 2) + p a * v ^ 2 :=
      fun a => by dsimp only [g]; ring
    simp_rw [hrew, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, hm₄, hv, hp]
    ring
  simpa [g] using E_prod_sum_sq p hp g (m₄ - v ^ 2) hg0 hgv univ

lemma E_prod_offdiag_sq {N : ℕ} {A : Type*} [Fintype A]
    (p : A → ℝ) (hp : ∑ a : A, p a = 1) (f : A → ℝ) (v : ℝ)
    (h0 : ∑ a : A, p a * f a = 0) (hv : ∑ a : A, p a * f a ^ 2 = v) :
    E_prod p (fun ω : Fin N → A =>
      (∑ i : Fin N, ∑ j ∈ univ.erase i, f (ω i) * f (ω j)) ^ 2) =
      2 * (N : ℝ) * ((N : ℝ) - 1) * v ^ 2 := by
  have hexp : ∀ ω : Fin N → A,
      (∑ i : Fin N, ∑ j ∈ univ.erase i, f (ω i) * f (ω j)) ^ 2 =
      ∑ i : Fin N, ∑ j ∈ univ.erase i, ∑ k : Fin N, ∑ l ∈ univ.erase k,
        f (ω i) * f (ω j) * f (ω k) * f (ω l) := fun ω => by
    rw [sq, sum_mul]
    refine sum_congr rfl fun i _ => ?_
    rw [sum_mul]
    refine sum_congr rfl fun j _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun l _ => by ring
  simp_rw [hexp]
  rw [E_prod_sum]
  have hinner : ∀ i : Fin N, ∀ j ∈ univ.erase i,
      E_prod p (fun ω => ∑ k : Fin N, ∑ l ∈ univ.erase k,
        f (ω i) * f (ω j) * f (ω k) * f (ω l)) = 2 * v ^ 2 := by
    intro i j hj
    have hji : j ≠ i := (mem_erase.mp hj).1
    rw [E_prod_sum]
    have hterm : ∀ k : Fin N,
        E_prod p (fun ω => ∑ l ∈ univ.erase k, f (ω i) * f (ω j) * f (ω k) * f (ω l)) =
        if k = i ∨ k = j then v ^ 2 else 0 := by
      intro k
      rw [E_prod_sum]
      have hkl : ∀ l ∈ univ.erase k,
          E_prod p (fun ω => f (ω i) * f (ω j) * f (ω k) * f (ω l)) =
          if (k = i ∧ l = j) ∨ (k = j ∧ l = i) then v ^ 2 else 0 := by
        intro l hl
        have hlk : l ≠ k := (mem_erase.mp hl).1
        by_cases hki : k = i
        · subst hki
          by_cases hlj : l = j
          · subst hlj
            simp only [true_and, true_or, ↓reduceIte]
            have hsq : (fun ω : Fin N → A => f (ω k) * f (ω l) * f (ω k) * f (ω l)) =
                fun ω => f (ω k) ^ 2 * f (ω l) ^ 2 := by funext ω; ring
            rw [hsq, E_prod_pair p hp hji.symm (fun a => f a ^ 2) (fun a => f a ^ 2), hv, sq]
          · simp only [hlj, and_false, hji.symm, false_and, or_self, ↓reduceIte]
            have hrew : (fun ω : Fin N → A => f (ω k) * f (ω j) * f (ω k) * f (ω l)) =
                fun ω => f (ω l) * (f (ω k) * f (ω j) * f (ω k)) := by funext ω; ring
            rw [hrew]
            exact E_prod_factor_isolated p l f _ (fun ω a => by
              simp [Function.update, hlk.symm, Ne.symm hlj]) h0
        · by_cases hkj : k = j
          · subst hkj
            by_cases hli : l = i
            · subst hli
              simp only [hji, false_and, true_and, or_true, ↓reduceIte]
              have hsq : (fun ω : Fin N → A => f (ω l) * f (ω k) * f (ω k) * f (ω l)) =
                  fun ω => f (ω l) ^ 2 * f (ω k) ^ 2 := by funext ω; ring
              rw [hsq, E_prod_pair p hp hji.symm (fun a => f a ^ 2) (fun a => f a ^ 2), hv, sq]
            · simp only [hji, false_and, hli, and_false, or_self, ↓reduceIte]
              have hrew : (fun ω : Fin N → A => f (ω i) * f (ω k) * f (ω k) * f (ω l)) =
                  fun ω => f (ω l) * (f (ω i) * f (ω k) * f (ω k)) := by funext ω; ring
              rw [hrew]
              exact E_prod_factor_isolated p l f _ (fun ω a => by
                simp [Function.update, hlk.symm, Ne.symm hli]) h0
          · simp only [hki, hkj, false_and, or_self, ↓reduceIte]
            have hrew : (fun ω : Fin N → A => f (ω i) * f (ω j) * f (ω k) * f (ω l)) =
                fun ω => f (ω k) * (f (ω i) * f (ω j) * f (ω l)) := by funext ω; ring
            rw [hrew]
            exact E_prod_factor_isolated p k f _ (fun ω a => by
              simp [Function.update, Ne.symm hki, Ne.symm hkj, hlk]) h0
      rw [sum_congr rfl hkl]
      by_cases hki : k = i
      · subst hki
        simp only [↓reduceIte, true_and, hji.symm, false_and, or_false]
        simp [hj]
      · by_cases hkj : k = j
        · subst hkj
          simp only [or_true, ↓reduceIte, hji, false_and, true_and, false_or]
          have hi_mem : i ∈ univ.erase k := mem_erase.mpr ⟨hji.symm, mem_univ i⟩
          simp [hi_mem]
        · simp [hki, hkj]
    simp_rw [hterm]
    have hsplit : ∑ k : Fin N, (if k = i ∨ k = j then v ^ 2 else 0) =
        ∑ k : Fin N, ((if k = i then v ^ 2 else 0) + (if k = j then v ^ 2 else 0)) := by
      refine sum_congr rfl fun k _ => ?_
      by_cases hki : k = i
      · subst hki; simp [hji.symm]
      · by_cases hkj : k = j
        · subst hkj; simp [hki]
        · simp [hki, hkj]
    rw [hsplit, sum_add_distrib]
    simp; ring
  have houter : ∑ i : Fin N, E_prod p (fun ω => ∑ j ∈ univ.erase i, ∑ k : Fin N, ∑ l ∈ univ.erase k,
        f (ω i) * f (ω j) * f (ω k) * f (ω l)) =
      ∑ i : Fin N, ∑ _j ∈ univ.erase i, (2 * v ^ 2) := by
    refine sum_congr rfl fun i _ => ?_
    rw [E_prod_sum]
    exact sum_congr rfl fun j hj => hinner i j hj
  rw [houter]
  have hcard : ∀ i : Fin N, (univ.erase i).card = N - 1 := fun i => by
    rw [card_erase_of_mem (mem_univ i), card_univ, Fintype.card_fin]
  simp_rw [sum_const, hcard, nsmul_eq_mul, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  cases N with
  | zero => simp
  | succ n => simp only [Nat.add_sub_cancel]; push_cast; ring

lemma E_prod_diag_offdiag_zero {N : ℕ} {A : Type*} [Fintype A]
    (p : A → ℝ) (f : A → ℝ) (v : ℝ)
    (h0 : ∑ a : A, p a * f a = 0) :
    E_prod p (fun ω : Fin N → A =>
      (∑ k : Fin N, (f (ω k) ^ 2 - v)) *
        (∑ i : Fin N, ∑ j ∈ univ.erase i, f (ω i) * f (ω j))) = 0 := by
  have hexp : ∀ ω : Fin N → A,
      (∑ k : Fin N, (f (ω k) ^ 2 - v)) *
        (∑ i : Fin N, ∑ j ∈ univ.erase i, f (ω i) * f (ω j)) =
      ∑ k : Fin N, ∑ i : Fin N, ∑ j ∈ univ.erase i,
        (f (ω k) ^ 2 - v) * f (ω i) * f (ω j) := fun ω => by
    rw [sum_mul]
    refine sum_congr rfl fun k _ => ?_
    rw [mul_sum]
    refine sum_congr rfl fun i _ => ?_
    rw [mul_sum]
    exact sum_congr rfl fun j _ => by ring
  simp_rw [hexp]
  rw [E_prod_sum]
  refine sum_eq_zero fun k _ => ?_
  rw [E_prod_sum]
  refine sum_eq_zero fun i _ => ?_
  rw [E_prod_sum]
  refine sum_eq_zero fun j hj => ?_
  have hji : j ≠ i := (mem_erase.mp hj).1
  by_cases hik : i = k
  · subst hik
    have hrew : (fun ω : Fin N → A => (f (ω i) ^ 2 - v) * f (ω i) * f (ω j)) =
        fun ω => f (ω j) * ((f (ω i) ^ 2 - v) * f (ω i)) := by funext ω; ring
    rw [hrew]
    exact E_prod_factor_isolated p j f _ (fun ω a => by simp [Function.update, hji.symm]) h0
  · have hrew : (fun ω : Fin N → A => (f (ω k) ^ 2 - v) * f (ω i) * f (ω j)) =
        fun ω => f (ω i) * ((f (ω k) ^ 2 - v) * f (ω j)) := by funext ω; ring
    rw [hrew]
    exact E_prod_factor_isolated p i f _ (fun ω a => by
      simp [Function.update, Ne.symm hik, hji]) h0

/-- Unmixed (local-credit) ContrastScore summed over `N` places: each place `i` graded on its OWN
    later return `Y_i = s_i + η_i`. -/
def U_local {N : ℕ} {Ωs Ωn : Type*} (s : Ωs → ℝ) (η : Ωn → ℝ)
    (ωs : Fin N → Ωs) (ωn : Fin N → Ωn) : ℝ :=
  ∑ i : Fin N, (2 * s (ωs i) * (s (ωs i) + η (ωn i)) - s (ωs i) ^ 2)

/-- Mixed-later-pay ContrastScore summed over `N` places: every place `i` graded against the SAME
    total later pay `Y_tot = ∑_j (s_j + η_j)` mixing all `N` places. -/
def U_mixed {N : ℕ} {Ωs Ωn : Type*} (s : Ωs → ℝ) (η : Ωn → ℝ)
    (ωs : Fin N → Ωs) (ωn : Fin N → Ωn) : ℝ :=
  ∑ i : Fin N, (2 * s (ωs i) * (∑ j : Fin N, (s (ωs j) + η (ωn j))) - s (ωs i) ^ 2)

/-- Both unmixed and mixed ContrastScores have identical unbiased mean `N * v_s`. -/
theorem E_indep_U_local_mean {N : ℕ} {Ωs Ωn : Type*} [Fintype Ωs] [Fintype Ωn]
    (ps : Ωs → ℝ) (pn : Ωn → ℝ) (s : Ωs → ℝ) (η : Ωn → ℝ) (v_s : ℝ)
    (hps : ∑ a, ps a = 1) (hpn : ∑ b, pn b = 1)
    (hs2 : ∑ a, ps a * s a ^ 2 = v_s) (hη0 : ∑ b, pn b * η b = 0) :
    E_indep ps pn (U_local (N := N) s η) = (N : ℝ) * v_s := by
  have hrew : U_local (N := N) s η = fun ωs ωn =>
      ∑ i : Fin N, (s (ωs i) ^ 2 * 1 + (2 * s (ωs i)) * η (ωn i)) := by
    funext ωs ωn
    unfold U_local
    exact sum_congr rfl fun i _ => by ring
  rw [hrew, E_indep_sum]
  calc
    ∑ i : Fin N, E_indep ps pn (fun ωs ωn => s (ωs i) ^ 2 * 1 + (2 * s (ωs i)) * η (ωn i))
        = ∑ i : Fin N, (E_prod ps (fun ωs => s (ωs i) ^ 2) * E_prod pn (fun _ => (1 : ℝ)) +
            E_prod ps (fun ωs => 2 * s (ωs i)) * E_prod pn (fun ωn => η (ωn i))) :=
          sum_congr rfl fun i _ => by rw [E_indep_add, E_indep_mul, E_indep_mul]
    _ = ∑ _i : Fin N, v_s := by
          refine sum_congr rfl fun i _ => ?_
          rw [E_prod_coord ps hps i (fun a => s a ^ 2), hs2,
            E_prod_const pn hpn 1, E_prod_coord pn hpn i η, hη0]
          ring
    _ = (N : ℝ) * v_s := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]

theorem E_indep_U_mixed_mean {N : ℕ} {Ωs Ωn : Type*} [Fintype Ωs] [Fintype Ωn]
    (ps : Ωs → ℝ) (pn : Ωn → ℝ) (s : Ωs → ℝ) (η : Ωn → ℝ) (v_s : ℝ)
    (hps : ∑ a, ps a = 1) (hpn : ∑ b, pn b = 1)
    (hs0 : ∑ a, ps a * s a = 0) (hs2 : ∑ a, ps a * s a ^ 2 = v_s)
    (hη0 : ∑ b, pn b * η b = 0) :
    E_indep ps pn (U_mixed (N := N) s η) = (N : ℝ) * v_s := by
  have hrew : U_mixed (N := N) s η = fun ωs ωn =>
      (2 * (∑ i : Fin N, s (ωs i)) ^ 2 - ∑ i : Fin N, s (ωs i) ^ 2) * 1 +
      (2 * ∑ i : Fin N, s (ωs i)) * (∑ j : Fin N, η (ωn j)) := by
    funext ωs ωn
    unfold U_mixed
    have h1 : ∀ i : Fin N,
        2 * s (ωs i) * (∑ j : Fin N, (s (ωs j) + η (ωn j))) - s (ωs i) ^ 2 =
        (2 * s (ωs i)) * (∑ j : Fin N, s (ωs j)) - s (ωs i) ^ 2 +
          (2 * s (ωs i)) * (∑ j : Fin N, η (ωn j)) := fun i => by
      rw [sum_add_distrib]; ring
    have h2 : ∑ i : Fin N, (2 * s (ωs i)) * (∑ j : Fin N, s (ωs j)) =
        2 * (∑ i : Fin N, s (ωs i)) ^ 2 := by
      rw [← sum_mul, ← mul_sum, sq]; ring
    have h3 : ∑ i : Fin N, (2 * s (ωs i)) * (∑ j : Fin N, η (ωn j)) =
        (2 * ∑ i : Fin N, s (ωs i)) * (∑ j : Fin N, η (ωn j)) := by
      rw [← sum_mul, ← mul_sum]
    simp_rw [h1, sum_add_distrib, sum_sub_distrib, h2, h3]
    ring
  rw [hrew, E_indep_add, E_indep_mul, E_indep_mul]
  rw [E_prod_const pn hpn 1, E_prod_sum pn univ (fun j ωn => η (ωn j))]
  have hηsum : ∑ j : Fin N, E_prod pn (fun ωn => η (ωn j)) = 0 :=
    sum_eq_zero fun j _ => by rw [E_prod_coord pn hpn j η, hη0]
  rw [hηsum, mul_zero, add_zero, mul_one]
  rw [E_prod_sub, E_prod_const_mul, E_prod_sum_sq ps hps s v_s hs0 hs2 univ, E_prod_sum]
  have hsq : ∑ i : Fin N, E_prod ps (fun ωs => s (ωs i) ^ 2) = (N : ℝ) * v_s := by
    calc ∑ i : Fin N, E_prod ps (fun ωs => s (ωs i) ^ 2) = ∑ _i : Fin N, v_s :=
          sum_congr rfl fun i _ => by rw [E_prod_coord ps hps i (fun a => s a ^ 2), hs2]
      _ = (N : ℝ) * v_s := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  rw [hsq, card_univ, Fintype.card_fin]; ring

/-- **Theorem 1A (Exact Variance of Unmixed Local ContrastScore):**
    `Var(U_local) = N * ((m_4 - v_s^2) + 4 * v_s * v_n)`, so `SNR_local = E² / Var` grows linearly
    in `N` (`SNR_local(N) = N * SNR_local(1)`). -/
theorem E_indep_U_local_var {N : ℕ} {Ωs Ωn : Type*} [Fintype Ωs] [Fintype Ωn]
    (ps : Ωs → ℝ) (pn : Ωn → ℝ) (s : Ωs → ℝ) (η : Ωn → ℝ) (v_s m₄ v_n : ℝ)
    (hps : ∑ a, ps a = 1) (hpn : ∑ b, pn b = 1)
    (hs2 : ∑ a, ps a * s a ^ 2 = v_s) (hs4 : ∑ a, ps a * s a ^ 4 = m₄)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n) :
    E_indep ps pn (fun ωs ωn => (U_local (N := N) s η ωs ωn - (N : ℝ) * v_s) ^ 2) =
      (N : ℝ) * ((m₄ - v_s ^ 2) + 4 * v_s * v_n) := by
  let A : (Fin N → Ωs) → ℝ := fun ωs => ∑ i : Fin N, (s (ωs i) ^ 2 - v_s)
  let B : (Fin N → Ωs) → (Fin N → Ωn) → ℝ := fun ωs ωn => 2 * ∑ i : Fin N, s (ωs i) * η (ωn i)
  have hdiff : ∀ ωs ωn, U_local (N := N) s η ωs ωn - (N : ℝ) * v_s = A ωs + B ωs ωn := fun ωs ωn => by
    unfold U_local; dsimp only [A, B]
    have hA_eq : ∑ i : Fin N, (s (ωs i) ^ 2 - v_s) = ∑ i : Fin N, s (ωs i) ^ 2 - (N : ℝ) * v_s := by
      rw [sum_sub_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    have h1 : ∑ i : Fin N, (2 * s (ωs i) * (s (ωs i) + η (ωn i)) - s (ωs i) ^ 2) =
        ∑ i : Fin N, s (ωs i) ^ 2 + 2 * ∑ i : Fin N, s (ωs i) * η (ωn i) := by
      rw [mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun i _ => by ring
    linarith
  have hsq : ∀ ωs ωn, (U_local (N := N) s η ωs ωn - (N : ℝ) * v_s) ^ 2 =
      (A ωs ^ 2 * 1) + (2 * A ωs * B ωs ωn) + B ωs ωn ^ 2 := fun ωs ωn => by
    rw [hdiff]; ring
  simp_rw [hsq]
  rw [E_indep_add, E_indep_add, E_indep_mul, E_prod_const pn hpn 1, mul_one]
  have hA : E_prod ps (fun ωs => A ωs ^ 2) = (N : ℝ) * (m₄ - v_s ^ 2) := by
    simpa [A] using E_prod_sum_sq_sub_var (ι := Fin N) ps hps s v_s m₄ hs2 hs4
  have hAB : E_indep ps pn (fun ωs ωn => 2 * A ωs * B ωs ωn) = 0 := by
    have hrew : ∀ ωs ωn, 2 * A ωs * B ωs ωn = ∑ i : Fin N, (4 * A ωs * s (ωs i)) * η (ωn i) :=
      fun ωs ωn => by
        dsimp only [B]
        have h1 : 2 * A ωs * (2 * ∑ i : Fin N, s (ωs i) * η (ωn i)) =
            (4 * A ωs) * ∑ i : Fin N, s (ωs i) * η (ωn i) := by ring
        rw [h1, mul_sum]
        exact sum_congr rfl fun i _ => by ring
    simp_rw [hrew]
    rw [E_indep_sum]
    refine sum_eq_zero fun i _ => ?_
    rw [E_indep_mul, E_prod_coord pn hpn i η, hη0, mul_zero]
  have hB : E_indep ps pn (fun ωs ωn => B ωs ωn ^ 2) = 4 * (N : ℝ) * v_s * v_n := by
    have hrew : ∀ ωs ωn, B ωs ωn ^ 2 =
        ∑ i : Fin N, ∑ j : Fin N, (4 * s (ωs i) * s (ωs j)) * (η (ωn i) * η (ωn j)) :=
      fun ωs ωn => by
        dsimp only [B]
        have h1 : (2 * ∑ i : Fin N, s (ωs i) * η (ωn i)) ^ 2 =
            4 * ((∑ i : Fin N, s (ωs i) * η (ωn i)) * (∑ j : Fin N, s (ωs j) * η (ωn j))) := by ring
        rw [h1, sum_mul, mul_sum]
        refine sum_congr rfl fun i _ => ?_
        rw [mul_sum, mul_sum]
        exact sum_congr rfl fun j _ => by ring
    simp_rw [hrew]
    rw [E_indep_sum]
    calc
      ∑ i : Fin N, E_indep ps pn (fun ωs ωn => ∑ j : Fin N, (4 * s (ωs i) * s (ωs j)) * (η (ωn i) * η (ωn j)))
          = ∑ i : Fin N, ∑ j : Fin N,
              E_prod ps (fun ωs => 4 * s (ωs i) * s (ωs j)) * E_prod pn (fun ωn => η (ωn i) * η (ωn j)) :=
            sum_congr rfl fun i _ => by
              rw [E_indep_sum]; exact sum_congr rfl fun j _ => E_indep_mul ps pn _ _
      _ = ∑ i : Fin N, ∑ j : Fin N, (if j = i then 4 * v_s * v_n else 0) := by
            refine sum_congr rfl fun i _ => sum_congr rfl fun j _ => ?_
            by_cases hji : j = i
            · subst hji
              simp only [↓reduceIte]
              have hs_eq : (fun ωs : Fin N → Ωs => 4 * s (ωs j) * s (ωs j)) =
                  fun ωs => 4 * s (ωs j) ^ 2 := by funext ωs; ring
              have hη_eq : (fun ωn : Fin N → Ωn => η (ωn j) * η (ωn j)) =
                  fun ωn => η (ωn j) ^ 2 := by funext ωn; ring
              rw [hs_eq, hη_eq, E_prod_const_mul, E_prod_coord ps hps j (fun a => s a ^ 2), hs2,
                E_prod_coord pn hpn j (fun b => η b ^ 2), hη2]
            · simp only [hji, ↓reduceIte]
              rw [E_prod_pair pn hpn (Ne.symm hji) η η, hη0, mul_zero, mul_zero]
      _ = ∑ _i : Fin N, (4 * v_s * v_n) := sum_congr rfl fun i _ => by simp
      _ = 4 * (N : ℝ) * v_s * v_n := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  rw [hA, hAB, hB]; ring

/-- **Theorem 1B (Exact Variance of Mixed-Later-Pay ContrastScore):**
    `Var(U_mixed) = N (m_4 - v_s²) + 8 N(N - 1) v_s² + 4 N² v_s v_n`.
    Both the noise variance (`4 N² v_s v_n`) AND cross-signal pollution (`8 N(N - 1) v_s²`) grow
    as `N²`, cancelling the `N²` growth of `E[U_mixed]² = (N v_s)²` completely! -/
theorem E_indep_U_mixed_var {N : ℕ} {Ωs Ωn : Type*} [Fintype Ωs] [Fintype Ωn]
    (ps : Ωs → ℝ) (pn : Ωn → ℝ) (s : Ωs → ℝ) (η : Ωn → ℝ) (v_s m₄ v_n : ℝ)
    (hps : ∑ a, ps a = 1) (hpn : ∑ b, pn b = 1)
    (hs0 : ∑ a, ps a * s a = 0) (hs2 : ∑ a, ps a * s a ^ 2 = v_s) (hs4 : ∑ a, ps a * s a ^ 4 = m₄)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n) :
    E_indep ps pn (fun ωs ωn => (U_mixed (N := N) s η ωs ωn - (N : ℝ) * v_s) ^ 2) =
      (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
        4 * (N : ℝ) ^ 2 * v_s * v_n := by
  let A : (Fin N → Ωs) → ℝ := fun ωs => ∑ i : Fin N, (s (ωs i) ^ 2 - v_s)
  let D : (Fin N → Ωs) → ℝ := fun ωs => ∑ i : Fin N, ∑ j ∈ univ.erase i, s (ωs i) * s (ωs j)
  let S : (Fin N → Ωs) → ℝ := fun ωs => ∑ i : Fin N, s (ωs i)
  let H : (Fin N → Ωn) → ℝ := fun ωn => ∑ j : Fin N, η (ωn j)
  have hdiff : ∀ ωs ωn, U_mixed (N := N) s η ωs ωn - (N : ℝ) * v_s =
      (A ωs + 2 * D ωs) + (2 * S ωs) * H ωn := fun ωs ωn => by
    unfold U_mixed; dsimp only [A, D, S, H]
    have hsplit_s : ∀ i : Fin N, ∑ j : Fin N, s (ωs j) = s (ωs i) + ∑ j ∈ univ.erase i, s (ωs j) :=
      fun i => (add_sum_erase univ (fun j => s (ωs j)) (mem_univ i)).symm
    have hsum_main : ∑ i : Fin N, (2 * s (ωs i) * (∑ j : Fin N, (s (ωs j) + η (ωn j))) - s (ωs i) ^ 2) =
        ∑ i : Fin N, s (ωs i) ^ 2 + 2 * ∑ i : Fin N, ∑ j ∈ univ.erase i, s (ωs i) * s (ωs j) +
        2 * (∑ i : Fin N, s (ωs i)) * (∑ j : Fin N, η (ωn j)) := by
      have h1 : ∀ i : Fin N,
          2 * s (ωs i) * (∑ j : Fin N, (s (ωs j) + η (ωn j))) - s (ωs i) ^ 2 =
          s (ωs i) ^ 2 + 2 * (∑ j ∈ univ.erase i, s (ωs i) * s (ωs j)) +
            (2 * s (ωs i)) * (∑ j : Fin N, η (ωn j)) := fun i => by
        rw [sum_add_distrib, hsplit_s i, ← mul_sum]; ring
      have h2 : ∑ i : Fin N, (2 * s (ωs i)) * (∑ j : Fin N, η (ωn j)) =
          2 * (∑ i : Fin N, s (ωs i)) * (∑ j : Fin N, η (ωn j)) := by
        rw [← sum_mul, ← mul_sum]
      simp_rw [h1, sum_add_distrib, h2, ← mul_sum]
    have hconst : ∑ _i : Fin N, v_s = (N : ℝ) * v_s := by
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hsum_main, ← hconst, sum_sub_distrib]
    ring
  have hsq : ∀ ωs ωn, (U_mixed (N := N) s η ωs ωn - (N : ℝ) * v_s) ^ 2 =
      ((A ωs + 2 * D ωs) ^ 2 * 1) + ((4 * (A ωs + 2 * D ωs) * S ωs) * H ωn) +
      ((4 * S ωs ^ 2) * H ωn ^ 2) := fun ωs ωn => by rw [hdiff]; ring
  simp_rw [hsq]
  rw [E_indep_add, E_indep_add, E_indep_mul, E_indep_mul, E_indep_mul,
    E_prod_const pn hpn 1, mul_one]
  have hH0 : E_prod pn H = 0 := by
    dsimp only [H]; rw [E_prod_sum]
    exact sum_eq_zero fun j _ => by rw [E_prod_coord pn hpn j η, hη0]
  rw [hH0, mul_zero, add_zero]
  have hAD_exp : ∀ ωs, (A ωs + 2 * D ωs) ^ 2 = A ωs ^ 2 + 4 * (A ωs * D ωs) + 4 * D ωs ^ 2 :=
    fun ωs => by ring
  simp_rw [hAD_exp]
  rw [E_prod_add, E_prod_add, E_prod_const_mul, E_prod_const_mul]
  have hA2 : E_prod ps (fun ωs => A ωs ^ 2) = (N : ℝ) * (m₄ - v_s ^ 2) := by
    simpa [A] using E_prod_sum_sq_sub_var (ι := Fin N) ps hps s v_s m₄ hs2 hs4
  have hAD0 : E_prod ps (fun ωs => A ωs * D ωs) = 0 := by
    simpa [A, D] using E_prod_diag_offdiag_zero (N := N) ps s v_s hs0
  have hD2 : E_prod ps (fun ωs => D ωs ^ 2) = 2 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 := by
    simpa [D] using E_prod_offdiag_sq (N := N) ps hps s v_s hs0 hs2
  have hS2 : E_prod ps (fun ωs => 4 * S ωs ^ 2) = 4 * (N : ℝ) * v_s := by
    rw [E_prod_const_mul]
    have h := E_prod_sum_sq (ι := Fin N) ps hps s v_s hs0 hs2 univ
    rw [card_univ, Fintype.card_fin] at h
    dsimp only [S]
    rw [h]; ring
  have hH2 : E_prod pn (fun ωn => H ωn ^ 2) = (N : ℝ) * v_n := by
    have h := E_prod_sum_sq (ι := Fin N) pn hpn η v_n hη0 hη2 univ
    rw [card_univ, Fintype.card_fin] at h
    simpa [H] using h
  rw [hA2, hAD0, hD2, hS2, hH2]
  ring

/-- **Corollary 1C (Exact SNR Scaling):**
    1. Unmixed: `SNR_local(N) = N · SNR_local(1)` (exact `N×` gain).
    2. Mixed (unconditional noise cap): `SNR_mixed(N) ≤ v_s / (4 v_n)` for EVERY `N ≥ 1`.
    3. Mixed (unconditional cross-signal cap): even with `v_n = 0`, `SNR_mixed(N) ≤ N / (8 (N - 1))`
       for every `N ≥ 2` (approaching `1/8`, never growing!).
    4. Mixed (kurtosis `m_4 ≤ 9 v_s²`, e.g. Gaussian `3` or Rademacher `1`): `SNR_mixed(N) ≤ SNR_local(1)`. -/
theorem local_snr_eq_N_mul_single {N : ℕ} {v_s m₄ v_n : ℝ} (hN : 0 < N)
    (hdenom : 0 < (m₄ - v_s ^ 2) + 4 * v_s * v_n) :
    ((N : ℝ) * v_s) ^ 2 / ((N : ℝ) * ((m₄ - v_s ^ 2) + 4 * v_s * v_n)) =
      (N : ℝ) * (v_s ^ 2 / ((m₄ - v_s ^ 2) + 4 * v_s * v_n)) := by
  have hNr : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have _ := hdenom
  field_simp [hNr.ne', hdenom.ne']

theorem mixed_snr_le_noise_cap {N : ℕ} {v_s m₄ v_n : ℝ} (hN : 1 ≤ N)
    (hvs : 0 < v_s) (hvn : 0 < v_n) (hm₄ : v_s ^ 2 ≤ m₄) :
    ((N : ℝ) * v_s) ^ 2 /
        ((N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
          4 * (N : ℝ) ^ 2 * v_s * v_n) ≤
      v_s / (4 * v_n) := by
  have hN1 : (1 : ℝ) ≤ N := Nat.one_le_cast.mpr hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hNm1 : (0 : ℝ) ≤ (N : ℝ) - 1 := by linarith
  have h4vn : 0 < 4 * v_n := by linarith
  have hden : 4 * (N : ℝ) ^ 2 * v_s * v_n ≤
      (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
        4 * (N : ℝ) ^ 2 * v_s * v_n := by
    have h1 : 0 ≤ (N : ℝ) * (m₄ - v_s ^ 2) := mul_nonneg hNpos.le (by linarith)
    have h2 : 0 ≤ 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 := by positivity
    linarith
  have hmix_pos : 0 < (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
      4 * (N : ℝ) ^ 2 * v_s * v_n := lt_of_lt_of_le (by positivity) hden
  rw [div_le_div_iff₀ hmix_pos h4vn]
  nlinarith

theorem mixed_snr_le_cross_signal_cap {N : ℕ} {v_s m₄ v_n : ℝ} (hN : 2 ≤ N)
    (hvs : 0 < v_s) (hvn : 0 ≤ v_n) (hm₄ : v_s ^ 2 ≤ m₄) :
    ((N : ℝ) * v_s) ^ 2 /
        ((N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
          4 * (N : ℝ) ^ 2 * v_s * v_n) ≤
      (N : ℝ) / (8 * ((N : ℝ) - 1)) := by
  have hN2 : (2 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hNm1 : (0 : ℝ) < (N : ℝ) - 1 := by linarith
  have h8 : 0 < 8 * ((N : ℝ) - 1) := by linarith
  have hden : 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 ≤
      (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
        4 * (N : ℝ) ^ 2 * v_s * v_n := by
    have h1 : 0 ≤ (N : ℝ) * (m₄ - v_s ^ 2) := mul_nonneg hNpos.le (by linarith)
    have h2 : 0 ≤ 4 * (N : ℝ) ^ 2 * v_s * v_n := by positivity
    linarith
  have hmix_pos : 0 < (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
      4 * (N : ℝ) ^ 2 * v_s * v_n := lt_of_lt_of_le (by positivity) hden
  rw [div_le_div_iff₀ hmix_pos h8]
  nlinarith

theorem mixed_snr_le_single_of_kurtosis {N : ℕ} {v_s m₄ v_n : ℝ} (hN : 1 ≤ N)
    (hm₄_hi : m₄ ≤ 9 * v_s ^ 2)
    (hdenom : 0 < (m₄ - v_s ^ 2) + 4 * v_s * v_n) :
    ((N : ℝ) * v_s) ^ 2 /
        ((N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
          4 * (N : ℝ) ^ 2 * v_s * v_n) ≤
      v_s ^ 2 / ((m₄ - v_s ^ 2) + 4 * v_s * v_n) := by
  have hN1 : (1 : ℝ) ≤ N := Nat.one_le_cast.mpr hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hNm1 : (0 : ℝ) ≤ (N : ℝ) - 1 := by linarith
  have hkurt : (0 : ℝ) ≤ 9 * v_s ^ 2 - m₄ := by linarith
  have hden : (N : ℝ) ^ 2 * ((m₄ - v_s ^ 2) + 4 * v_s * v_n) ≤
      (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
        4 * (N : ℝ) ^ 2 * v_s * v_n := by
    have hdiff : ((N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
        4 * (N : ℝ) ^ 2 * v_s * v_n) -
        (N : ℝ) ^ 2 * ((m₄ - v_s ^ 2) + 4 * v_s * v_n) =
        (N : ℝ) * ((N : ℝ) - 1) * (9 * v_s ^ 2 - m₄) := by ring
    have hnn : 0 ≤ (N : ℝ) * ((N : ℝ) - 1) * (9 * v_s ^ 2 - m₄) := by positivity
    linarith
  have hmix_pos : 0 < (N : ℝ) * (m₄ - v_s ^ 2) + 8 * (N : ℝ) * ((N : ℝ) - 1) * v_s ^ 2 +
      4 * (N : ℝ) ^ 2 * v_s * v_n := lt_of_lt_of_le (by positivity) hden
  rw [div_le_div_iff₀ hmix_pos hdenom]
  nlinarith

/-- **Theorem 1D (Exact Arbitrary-Mixing Fixed-Gram Correlation-Estimator Noise-MSE):**
    Fitting `d` shared contrast parameters `θ ∈ ℝ^d` across `N` independent local events
    `z_i ∈ ℝ^d` (`E[z_{i,k}] = 0`, `E[z_{i,k}²] = 1`) via the population-normalized (fixed-Gram)
    correlation estimator `(1/N) ∑_i z_i Y_i`, where place `i`'s noise target `Y_i = ∑_{j ∈ B i} η_j`
    mixes an arbitrary subset `B i ⊆ Fin N` of places (`E[η_j] = 0`, `E[η_j²] = v_n`):
      `E[ ‖(1/N) ∑_i z_i Y_i‖² ] = ((∑_i |B i|) / N²) * d * v_n`.
    (Note: this isolates external noise `η`; cross-signal `s_j` pollution is already captured by
    Theorem 1B's `8 N(N - 1) v_s²`. Parameter sharing `d` vs `N d` is what makes `M = 1` gain `N`.) -/
theorem general_mix_ols_mse {N d : ℕ} {Ωz Ωn : Type*} [Fintype Ωz] [Fintype Ωn]
    (hN : 0 < N) (pz : Ωz → ℝ) (pn : Ωn → ℝ) (z : Ωz → Fin d → ℝ) (η : Ωn → ℝ) (v_n : ℝ)
    (hpz : ∑ a, pz a = 1) (hpn : ∑ b, pn b = 1)
    (hz0 : ∀ k : Fin d, ∑ a, pz a * z a k = 0)
    (hz2 : ∀ k : Fin d, ∑ a, pz a * z a k ^ 2 = 1)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n)
    (B : Fin N → Finset (Fin N)) :
    E_indep pz pn (fun (ωz : Fin N → Ωz) (ωn : Fin N → Ωn) =>
      ∑ k : Fin d, ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * (∑ j ∈ B i, η (ωn j))) ^ 2) =
      ((∑ i : Fin N, ((B i).card : ℝ)) / (N : ℝ) ^ 2) * (d : ℝ) * v_n := by
  have hNr : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  rw [E_indep_sum]
  have hcoord : ∀ k : Fin d,
      E_indep pz pn (fun ωz ωn =>
        ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * (∑ j ∈ B i, η (ωn j))) ^ 2) =
        ((∑ i : Fin N, ((B i).card : ℝ)) / (N : ℝ) ^ 2) * v_n := by
    intro k
    have hexp : ∀ (ωz : Fin N → Ωz) (ωn : Fin N → Ωn),
        ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * (∑ j ∈ B i, η (ωn j))) ^ 2 =
        (1 / (N : ℝ) ^ 2) * ∑ i : Fin N, ∑ i' : Fin N,
          (z (ωz i) k * z (ωz i') k) * ((∑ j ∈ B i, η (ωn j)) * (∑ j' ∈ B i', η (ωn j'))) :=
      fun ωz ωn => by
        have h1 : ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * (∑ j ∈ B i, η (ωn j))) ^ 2 =
            (1 / (N : ℝ) ^ 2) *
              ((∑ i : Fin N, z (ωz i) k * (∑ j ∈ B i, η (ωn j))) *
               (∑ i' : Fin N, z (ωz i') k * (∑ j' ∈ B i', η (ωn j')))) := by ring
        rw [h1]; congr 1
        rw [sum_mul]
        refine sum_congr rfl fun i _ => ?_
        rw [mul_sum]
        exact sum_congr rfl fun i' _ => by ring
    simp_rw [hexp]
    rw [E_indep_const_mul, E_indep_sum]
    have hdiag : ∀ i : Fin N,
        E_indep pz pn (fun ωz ωn => ∑ i' : Fin N,
          (z (ωz i) k * z (ωz i') k) * ((∑ j ∈ B i, η (ωn j)) * (∑ j' ∈ B i', η (ωn j')))) =
        ((B i).card : ℝ) * v_n := by
      intro i
      rw [E_indep_sum]
      calc
        ∑ i' : Fin N, E_indep pz pn (fun ωz ωn =>
            (z (ωz i) k * z (ωz i') k) * ((∑ j ∈ B i, η (ωn j)) * (∑ j' ∈ B i', η (ωn j'))))
            = ∑ i' : Fin N,
                E_prod pz (fun ωz => z (ωz i) k * z (ωz i') k) *
                E_prod pn (fun ωn => (∑ j ∈ B i, η (ωn j)) * (∑ j' ∈ B i', η (ωn j'))) :=
              sum_congr rfl fun i' _ => E_indep_mul pz pn _ _
        _ = ∑ i' : Fin N, (if i' = i then ((B i).card : ℝ) * v_n else 0) := by
              refine sum_congr rfl fun i' _ => ?_
              by_cases h : i' = i
              · subst h
                simp only [↓reduceIte]
                have hz_eq : (fun ωz : Fin N → Ωz => z (ωz i') k * z (ωz i') k) =
                    fun ωz => z (ωz i') k ^ 2 := by funext ωz; ring
                have hη_eq : (fun ωn : Fin N → Ωn => (∑ j ∈ B i', η (ωn j)) * (∑ j' ∈ B i', η (ωn j'))) =
                    fun ωn => (∑ j ∈ B i', η (ωn j)) ^ 2 := by funext ωn; ring
                rw [hz_eq, hη_eq, E_prod_coord pz hpz i' (fun a => z a k ^ 2), hz2 k, one_mul,
                  E_prod_sum_sq pn hpn η v_n hη0 hη2 (B i')]
              · simp only [h, ↓reduceIte]
                rw [E_prod_pair pz hpz (Ne.symm h) (fun a => z a k) (fun a => z a k),
                  hz0 k, mul_zero, zero_mul]
        _ = ((B i).card : ℝ) * v_n := by simp
    simp_rw [hdiag, ← sum_mul]
    field_simp [hNr.ne']
  simp_rw [hcoord, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- Uniform `M`-place partial mixing (`|B i| = M`): MSE = `(M / N) * d * v_n` (count falls by `N / M`). -/
theorem partial_mix_ols_mse {N d M : ℕ} {Ωz Ωn : Type*} [Fintype Ωz] [Fintype Ωn]
    (hN : 0 < N) (pz : Ωz → ℝ) (pn : Ωn → ℝ) (z : Ωz → Fin d → ℝ) (η : Ωn → ℝ) (v_n : ℝ)
    (hpz : ∑ a, pz a = 1) (hpn : ∑ b, pn b = 1)
    (hz0 : ∀ k : Fin d, ∑ a, pz a * z a k = 0)
    (hz2 : ∀ k : Fin d, ∑ a, pz a * z a k ^ 2 = 1)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n)
    (B : Fin N → Finset (Fin N)) (hB : ∀ i : Fin N, (B i).card = M) :
    E_indep pz pn (fun (ωz : Fin N → Ωz) (ωn : Fin N → Ωn) =>
      ∑ k : Fin d, ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * (∑ j ∈ B i, η (ωn j))) ^ 2) =
      ((M : ℝ) / (N : ℝ)) * (d : ℝ) * v_n := by
  have h := general_mix_ols_mse hN pz pn z η v_n hpz hpn hz0 hz2 hη0 hη2 B
  have hsum : ∑ i : Fin N, ((B i).card : ℝ) = (N : ℝ) * (M : ℝ) := by
    simp_rw [hB, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hNr : (N : ℝ) ≠ 0 := (Nat.cast_pos.mpr hN).ne'
  rw [hsum] at h
  refine h.trans ?_
  field_simp [hNr]

/-- **Theorem 1E (Causal Later Pay `j ≥ i` Still Gives ZERO `1/N` Reduction — At Most `2×`):**
    When place `i` is scored strictly against **causal later pay** `B_later i = {j | i ≤ j}`
    (dropping past places `j < i`), exact noise-MSE is `((N + 1) / (2 * N)) * d * v_n ≥ (1/2) * d * v_n`. -/
theorem causal_later_ols_mse {N d : ℕ} {Ωz Ωn : Type*} [Fintype Ωz] [Fintype Ωn]
    (hN : 0 < N) (pz : Ωz → ℝ) (pn : Ωn → ℝ) (z : Ωz → Fin d → ℝ) (η : Ωn → ℝ) (v_n : ℝ)
    (hpz : ∑ a, pz a = 1) (hpn : ∑ b, pn b = 1)
    (hz0 : ∀ k : Fin d, ∑ a, pz a * z a k = 0)
    (hz2 : ∀ k : Fin d, ∑ a, pz a * z a k ^ 2 = 1)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n) :
    E_indep pz pn (fun (ωz : Fin N → Ωz) (ωn : Fin N → Ωn) =>
      ∑ k : Fin d,
        ((1 / (N : ℝ)) * ∑ i : Fin N,
          z (ωz i) k * (∑ j ∈ univ.filter (fun j : Fin N => i ≤ j), η (ωn j))) ^ 2) =
      (((N : ℝ) + 1) / (2 * (N : ℝ))) * (d : ℝ) * v_n := by
  have h := general_mix_ols_mse hN pz pn z η v_n hpz hpn hz0 hz2 hη0 hη2
    (fun i => univ.filter (fun j : Fin N => i ≤ j))
  have hcard_eq : ∀ i : Fin N,
      ((univ.filter (fun j : Fin N => i ≤ j)).card : ℝ) =
      ∑ j : Fin N, (if i ≤ j then (1 : ℝ) else 0) := fun i => by simp
  have hsym : (∑ i : Fin N, ∑ j : Fin N, (if i ≤ j then (1 : ℝ) else 0)) =
      ∑ i : Fin N, ∑ j : Fin N, (if j ≤ i then (1 : ℝ) else 0) := sum_comm
  have hdouble : (∑ i : Fin N, ∑ j : Fin N, (if i ≤ j then (1 : ℝ) else 0)) +
      (∑ i : Fin N, ∑ j : Fin N, (if j ≤ i then (1 : ℝ) else 0)) =
      (N : ℝ) ^ 2 + (N : ℝ) := by
    rw [← sum_add_distrib]
    have hinner : ∀ i : Fin N,
        (∑ j : Fin N, (if i ≤ j then (1 : ℝ) else 0)) +
          (∑ j : Fin N, (if j ≤ i then (1 : ℝ) else 0)) =
        (N : ℝ) + 1 := by
      intro i
      rw [← sum_add_distrib]
      have hpt : ∀ j : Fin N,
          (if i ≤ j then (1 : ℝ) else 0) + (if j ≤ i then (1 : ℝ) else 0) =
          1 + (if j = i then (1 : ℝ) else 0) := fun j => by
        rcases lt_trichotomy i j with hlt | heq | hgt
        · simp [hlt.le, not_le.mpr hlt, ne_of_gt hlt]
        · subst heq; simp
        · simp [hgt.le, not_le.mpr hgt, ne_of_lt hgt]
      simp_rw [hpt, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      simp
    simp_rw [hinner, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  have hsum : ∑ i : Fin N, ((univ.filter (fun j : Fin N => i ≤ j)).card : ℝ) =
      (N : ℝ) * ((N : ℝ) + 1) / 2 := by
    simp_rw [hcard_eq]
    linarith
  have hNr : (N : ℝ) ≠ 0 := (Nat.cast_pos.mpr hN).ne'
  rw [hsum] at h
  refine h.trans ?_
  field_simp [hNr]

theorem mixed_ols_mse_eq_single {N d : ℕ} {Ωz Ωn : Type*} [Fintype Ωz] [Fintype Ωn]
    (hN : 0 < N) (pz : Ωz → ℝ) (pn : Ωn → ℝ) (z : Ωz → Fin d → ℝ) (η : Ωn → ℝ) (v_n : ℝ)
    (hpz : ∑ a, pz a = 1) (hpn : ∑ b, pn b = 1)
    (hz0 : ∀ k : Fin d, ∑ a, pz a * z a k = 0)
    (hz2 : ∀ k : Fin d, ∑ a, pz a * z a k ^ 2 = 1)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n) :
    E_indep pz pn (fun (ωz : Fin N → Ωz) (ωn : Fin N → Ωn) =>
      ∑ k : Fin d, ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * (∑ j : Fin N, η (ωn j))) ^ 2) =
      (d : ℝ) * v_n := by
  have h := partial_mix_ols_mse (N := N) (d := d) (M := N) hN pz pn z η v_n hpz hpn hz0 hz2 hη0 hη2
    (fun _ => univ) (fun _ => by simp)
  have hNr : (N : ℝ) ≠ 0 := (Nat.cast_pos.mpr hN).ne'
  rw [div_self hNr, one_mul] at h
  exact h

theorem local_ols_mse_eq_div_N {N d : ℕ} {Ωz Ωn : Type*} [Fintype Ωz] [Fintype Ωn]
    (hN : 0 < N) (pz : Ωz → ℝ) (pn : Ωn → ℝ) (z : Ωz → Fin d → ℝ) (η : Ωn → ℝ) (v_n : ℝ)
    (hpz : ∑ a, pz a = 1) (hpn : ∑ b, pn b = 1)
    (hz0 : ∀ k : Fin d, ∑ a, pz a * z a k = 0)
    (hz2 : ∀ k : Fin d, ∑ a, pz a * z a k ^ 2 = 1)
    (hη0 : ∑ b, pn b * η b = 0) (hη2 : ∑ b, pn b * η b ^ 2 = v_n) :
    E_indep pz pn (fun (ωz : Fin N → Ωz) (ωn : Fin N → Ωn) =>
      ∑ k : Fin d, ((1 / (N : ℝ)) * ∑ i : Fin N, z (ωz i) k * η (ωn i)) ^ 2) =
      (d : ℝ) * v_n / (N : ℝ) := by
  have h := partial_mix_ols_mse (N := N) (d := d) (M := 1) hN pz pn z η v_n hpz hpn hz0 hz2 hη0 hη2
    (fun i => {i}) (fun _ => card_singleton _)
  simpa [div_eq_mul_inv, mul_comm, mul_left_comm, mul_assoc] using h

end MixedVsLocalSNR

/-! ## Section 2: Part (b) — Exact Decoupling Premise & Failure Witnesses -/

section MultiPlaceDecoupled

variable {S Ω X O : Type*}
  [Fintype S] [DecidableEq S]
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

/-- Number of visits to place `s` among remaining steps `0, 1, ..., L - 1` under schedule `sched`. -/
def visitCount (sched : ℕ → S) : ℕ → S → ℕ
  | 0, _ => 0
  | L + 1, s => visitCount sched L s + if sched L = s then 1 else 0

/-- Full Bayes optimal value over a decoupled multi-place world with action-independent schedule
    `sched`, product beliefs `b : S → Belief Ω`, and shared local model `M`. -/
noncomputable def W_multi (sched : ℕ → S) (M : EpisodicBayesModel Ω X O) :
    ℕ → (S → Belief Ω) → ℝ
  | 0, _ => 0
  | L + 1, b =>
      univ.sup' univ_nonempty fun x =>
        M.meanPay (b (sched L)) x +
          ∑ o : O, M.obsProb (b (sched L)) x o *
            W_multi sched M L (Function.update b (sched L) (M.post (b (sched L)) x o))

/-- Full Bayes Q-function in the decoupled multi-place world. -/
noncomputable def Q_multi (sched : ℕ → S) (M : EpisodicBayesModel Ω X O)
    (L : ℕ) (b : S → Belief Ω) (x : X) : ℝ :=
  M.meanPay (b (sched L)) x +
    ∑ o : O, M.obsProb (b (sched L)) x o *
      W_multi sched M L (Function.update b (sched L) (M.post (b (sched L)) x o))

/-- **Theorem 2A (Exact Additive Decomposition Under Decoupling + Exchangeability):**
    When place transitions are action-independent (`sched`), per-place worlds/beliefs are decoupled
    (`b : S → Belief Ω`), and every place shares the same local Bayes model `M`, the full optimal
    value decomposes additively across places:
      `W_multi sched M L b = ∑ s : S, M.W (visitCount sched L s) (b s)`. -/
theorem decoupled_multiplace_additivity (sched : ℕ → S) (M : EpisodicBayesModel Ω X O) :
    ∀ (L : ℕ) (b : S → Belief Ω),
      W_multi sched M L b = ∑ s : S, M.W (visitCount sched L s) (b s)
  | 0, b => by simp [W_multi, visitCount, EpisodicBayesModel.W_zero]
  | L + 1, b => by
      let s₀ : S := sched L
      have hih : ∀ b', W_multi sched M L b' = ∑ s : S, M.W (visitCount sched L s) (b' s) :=
        fun b' => decoupled_multiplace_additivity sched M L b'
      have hQ_eq : ∀ x : X,
          M.meanPay (b s₀) x +
            ∑ o : O, M.obsProb (b s₀) x o *
              W_multi sched M L (Function.update b s₀ (M.post (b s₀) x o)) =
          (M.meanPay (b s₀) x + M.after (M.W (visitCount sched L s₀)) (b s₀) x) +
            ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s) := by
        intro x
        have hstep : ∀ o : O,
            W_multi sched M L (Function.update b s₀ (M.post (b s₀) x o)) =
            M.W (visitCount sched L s₀) (M.post (b s₀) x o) +
              ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s) := by
          intro o
          rw [hih, ← add_sum_erase univ _ (mem_univ s₀)]
          simp only [Function.update_self]
          congr 1
          refine sum_congr rfl fun s hs => ?_
          have hne : s ≠ s₀ := (mem_erase.mp hs).1
          simp [Function.update, hne]
        simp_rw [hstep, mul_add, sum_add_distrib, ← sum_mul, M.obsProb_sum_one, one_mul]
        unfold EpisodicBayesModel.after
        ring
      have hW_split : ∑ s : S, M.W (visitCount sched (L + 1) s) (b s) =
          M.W (visitCount sched L s₀ + 1) (b s₀) +
            ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s) := by
        rw [← add_sum_erase univ _ (mem_univ s₀)]
        congr 1
        · simp [visitCount, s₀]
        · refine sum_congr rfl fun s hs => ?_
          have hne : s ≠ s₀ := (mem_erase.mp hs).1
          simp [visitCount, s₀, hne.symm]
      rw [hW_split]
      change (univ.sup' univ_nonempty fun x =>
        M.meanPay (b s₀) x +
          ∑ o : O, M.obsProb (b s₀) x o *
            W_multi sched M L (Function.update b s₀ (M.post (b s₀) x o))) = _
      simp_rw [hQ_eq]
      have hsup_add : (univ.sup' univ_nonempty fun x : X =>
            (M.meanPay (b s₀) x + M.after (M.W (visitCount sched L s₀)) (b s₀) x) +
              ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s)) =
          (univ.sup' univ_nonempty fun x : X =>
            M.meanPay (b s₀) x + M.after (M.W (visitCount sched L s₀)) (b s₀) x) +
            ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s) := by
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => add_le_add
            (le_sup' (f := fun x' => M.meanPay (b s₀) x' + M.after (M.W (visitCount sched L s₀)) (b s₀) x')
              (mem_univ x)) le_rfl
        · obtain ⟨x, _, hx⟩ := exists_mem_eq_sup' univ_nonempty
            (fun x' => M.meanPay (b s₀) x' + M.after (M.W (visitCount sched L s₀)) (b s₀) x')
          rw [hx]
          exact le_sup' (f := fun x' =>
            (M.meanPay (b s₀) x' + M.after (M.W (visitCount sched L s₀)) (b s₀) x') +
              ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s)) (mem_univ x)
      rw [hsup_add]
      congr 1

/-- **Theorem 2B (Shared Local Action-Contrast Factorization):**
    Under the decoupling + exchangeability premise of Theorem 2A, EVERY action contrast at place
    `s₀ = sched L` depends ONLY on `(visitCount sched L s₀, b s₀)` through ONE shared function
    `M.Q_ctr` across all places `S`; every other place `j ≠ s₀` cancels identically. -/
theorem decoupled_action_contrast_local (sched : ℕ → S) (M : EpisodicBayesModel Ω X O)
    (L : ℕ) (b : S → Belief Ω) (x y : X) :
    Q_multi sched M L b x - Q_multi sched M L b y =
      M.Q_ctr (visitCount sched L (sched L)) (b (sched L)) x -
        M.Q_ctr (visitCount sched L (sched L)) (b (sched L)) y := by
  let s₀ : S := sched L
  have hQ : ∀ a : X, Q_multi sched M L b a =
      (M.meanPay (b s₀) a + M.after (M.W (visitCount sched L s₀)) (b s₀) a) +
        ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s) := by
    intro a
    change M.meanPay (b s₀) a +
      ∑ o : O, M.obsProb (b s₀) a o *
        W_multi sched M L (Function.update b s₀ (M.post (b s₀) a o)) = _
    have hstep : ∀ o : O,
        W_multi sched M L (Function.update b s₀ (M.post (b s₀) a o)) =
        M.W (visitCount sched L s₀) (M.post (b s₀) a o) +
          ∑ s ∈ univ.erase s₀, M.W (visitCount sched L s) (b s) := by
      intro o
      rw [decoupled_multiplace_additivity, ← add_sum_erase univ _ (mem_univ s₀)]
      simp only [Function.update_self]
      congr 1
      refine sum_congr rfl fun s hs => ?_
      rw [Function.update_of_ne (mem_erase.mp hs).1]
    simp_rw [hstep, mul_add, sum_add_distrib, ← sum_mul, M.obsProb_sum_one, one_mul]
    unfold EpisodicBayesModel.after
    ring
  rw [hQ x, hQ y, M.Q_ctr_sub_eq]
  ring

end MultiPlaceDecoupled

/-! ### Failure Witnesses for Part (b): Visitation Coupling & Cross-Place Spillover -/

/-- Exact Bayes optimal value in the 2-place steering world (`false` = back-crawl paying `0`,
    `true` = absorbing upright running paying `R`). At `false`, `a = true` tests whether `ω = true`
    and if so transitions irreversibly to `true` (never returning to `false`). -/
noncomputable def W_steer (R : ℝ) : ℕ → Bool → Belief Bool → ℝ
  | 0, _, _ => 0
  | L + 1, true, _ => R + W_steer R L true (pointBelief true)
  | L + 1, false, b =>
      max (W_steer R L false b)
        (b.p true * W_steer R L true (pointBelief true) +
          b.p false * W_steer R L false (pointBelief false))

lemma W_steer_true (R : ℝ) : ∀ L : ℕ, W_steer R L true (pointBelief true) = (L : ℝ) * R
  | 0 => by simp [W_steer]
  | L + 1 => by rw [W_steer, W_steer_true R L]; push_cast; ring

lemma W_steer_false_point_false (R : ℝ) : ∀ L : ℕ, W_steer R L false (pointBelief false) = 0
  | 0 => by simp [W_steer]
  | L + 1 => by
      rw [W_steer, W_steer_false_point_false R L]
      simp [pointBelief]

/-- **Theorem 2C (Visitation Coupling Breaks Local-Only Worth — HalfCheetah Failure Mode):**
    In `W_steer R`, place `false` has IDENTICAL local pay (`0`), IDENTICAL local likelihood, and
    NEVER returns once you succeed (you absorb into `true`). Yet for every `R ≥ 0` and `L : ℕ`,
      `W_steer R (L + 1) false fairPrior = (1 / 2) * L * R`,
    so `W_steer R - W_steer 0 = (1 / 2) * L * R` is governed entirely by the destination `true`'s
    pay `R`, NOT by `κ_local(false)` alone. -/
theorem visitation_coupling_breaks_local {R : ℝ} (hR : 0 ≤ R) :
    ∀ L : ℕ, W_steer R (L + 1) false fairPrior = (1 / 2 : ℝ) * (L : ℝ) * R
  | 0 => by simp [W_steer]
  | L + 1 => by
      rw [W_steer, visitation_coupling_breaks_local hR L, W_steer_true R (L + 1),
        W_steer_false_point_false R (L + 1)]
      have hfair : fairPrior.p true = (1 / 2 : ℝ) := rfl
      rw [hfair]
      push_cast
      rw [max_eq_right (by nlinarith)]
      ring

/-- Exact Bayes optimal value of a genuine 2-place shared-world model (`false → true → true …`):
    at `false`, both actions pay `0` and step to `true` (`a = true` reveals `ω`, `a = false`
    reveals nothing); at `true`, both actions stay at `true`, paying `if x = ω then 1 else -1`
    uninformatively (so lived rows near `true` remain empty after a turn at `false`). -/
noncomputable def W_shared : ℕ → Bool → Belief Bool → ℝ
  | 0, _, _ => 0
  | L + 1, true, b =>
      max (∑ ω : Bool, b.p ω * (if false = ω then (1 : ℝ) else -1))
          (∑ ω : Bool, b.p ω * (if true = ω then (1 : ℝ) else -1)) +
        W_shared L true b
  | L + 1, false, b =>
      max (W_shared L true b)
          (b.p true * W_shared L true (pointBelief true) +
            b.p false * W_shared L true (pointBelief false))

/-- Action-value `Q_shared` in the 2-place shared-world model. -/
noncomputable def Q_shared (L : ℕ) : Bool → Belief Bool → Bool → ℝ
  | true, b, x =>
      (∑ ω : Bool, b.p ω * (if x = ω then (1 : ℝ) else -1)) + W_shared L true b
  | false, b, false => W_shared L true b
  | false, b, true =>
      b.p true * W_shared L true (pointBelief true) +
        b.p false * W_shared L true (pointBelief false)

lemma W_shared_true_fair : ∀ L : ℕ, W_shared L true fairPrior = 0
  | 0 => rfl
  | L + 1 => by
      rw [W_shared, W_shared_true_fair L]
      have hf : ∑ ω : Bool, fairPrior.p ω * (if false = ω then (1 : ℝ) else -1) = 0 := by
        simp [fairPrior]
      have ht : ∑ ω : Bool, fairPrior.p ω * (if true = ω then (1 : ℝ) else -1) = 0 := by
        simp [fairPrior]
      rw [hf, ht, max_self, add_zero]

lemma W_shared_true_point (ω₀ : Bool) : ∀ L : ℕ, W_shared L true (pointBelief ω₀) = (L : ℝ)
  | 0 => by simp [W_shared]
  | L + 1 => by
      rw [W_shared, W_shared_true_point ω₀ L]
      cases ω₀
      · have hf : ∑ ω : Bool, (pointBelief false).p ω * (if false = ω then (1 : ℝ) else -1) = 1 := by
          simp [pointBelief]
        have ht : ∑ ω : Bool, (pointBelief false).p ω * (if true = ω then (1 : ℝ) else -1) = -1 := by
          simp [pointBelief]
        rw [hf, ht, max_eq_left (by norm_num)]; push_cast; ring
      · have hf : ∑ ω : Bool, (pointBelief true).p ω * (if false = ω then (1 : ℝ) else -1) = -1 := by
          simp [pointBelief]
        have ht : ∑ ω : Bool, (pointBelief true).p ω * (if true = ω then (1 : ℝ) else -1) = 1 := by
          simp [pointBelief]
        rw [hf, ht, max_eq_right (by norm_num)]; push_cast; ring

/-- **Theorem 2D (Cross-Place Information Spillover Breaks Local-Memory Representation):**
    In the 2-place shared-world model `W_shared`, observing `ω` at `false` leaves lived rows near
    `true` completely empty, yet:
    1. raises `W_shared L true` from `0` (unrevealed) to `L` (`+1`/visit, revealed at `false`),
    2. makes `false`'s own action contrast `Q_shared L false fairPrior true - Q_shared L false fairPrior false = L`,
    3. induces opposite optimal actions at `true` (`Q_shared L true (pointBelief true) true > false`
       vs `Q_shared L true (pointBelief false) false > true`) despite identical empty lived rows
       near `true`! -/
theorem shared_world_breaks_local (L : ℕ) :
    W_shared L true fairPrior = 0 ∧
    W_shared L true (pointBelief true) = (L : ℝ) ∧
    W_shared L true (pointBelief false) = (L : ℝ) ∧
    Q_shared L false fairPrior true - Q_shared L false fairPrior false = (L : ℝ) ∧
    Q_shared L true (pointBelief true) true - Q_shared L true (pointBelief true) false = 2 ∧
    Q_shared L true (pointBelief false) false - Q_shared L true (pointBelief false) true = 2 := by
  refine ⟨W_shared_true_fair L, W_shared_true_point true L, W_shared_true_point false L, ?_, ?_, ?_⟩
  · simp only [Q_shared]
    rw [W_shared_true_fair L, W_shared_true_point true L, W_shared_true_point false L]
    have h1 : fairPrior.p true = (1 / 2 : ℝ) := rfl
    have h2 : fairPrior.p false = (1 / 2 : ℝ) := rfl
    rw [h1, h2]; ring
  · simp only [Q_shared]
    have ht : ∑ ω : Bool, (pointBelief true).p ω * (if true = ω then (1 : ℝ) else -1) = 1 := by
      simp [pointBelief]
    have hf : ∑ ω : Bool, (pointBelief true).p ω * (if false = ω then (1 : ℝ) else -1) = -1 := by
      simp [pointBelief]
    rw [ht, hf]; ring
  · simp only [Q_shared]
    have hf : ∑ ω : Bool, (pointBelief false).p ω * (if false = ω then (1 : ℝ) else -1) = 1 := by
      simp [pointBelief]
    have ht : ∑ ω : Bool, (pointBelief false).p ω * (if true = ω then (1 : ℝ) else -1) = -1 := by
      simp [pointBelief]
    rw [hf, ht]; ring

/-! ## Section 3: Part (c) — Local-Memory 1-Step TD Blindness & Next-Visit Remedy -/

section LocalMemoryTD

/-- Trivial known-0 place `B` (`s = true`): pays `0` and emits constant uninformative `o = false`. -/
def zeroPlaceModel : EpisodicBayesModel Bool Bool Bool where
  pay _ _ := 0
  lik _ _ o := if o = false then 1 else 0
  lik_nonneg _ _ o := by split_ifs <;> norm_num
  lik_sum _ _ := by simp

/-- Per-place model in the decoupled 2-place alternating cycle `false ↔ true`:
    `false` = `barrierModel` (unknown risky arm), `true` = `zeroPlaceModel` (known 0). -/
def cycleModel (s : Bool) : EpisodicBayesModel Bool Bool Bool :=
  if s then zeroPlaceModel else barrierModel

/-- Full Bayes optimal value of the decoupled 2-place cycle `s' = !s`. -/
noncomputable def W_cycle : ℕ → Bool → (Bool → Belief Bool) → ℝ
  | 0, _, _ => 0
  | n + 1, s, b =>
      univ.sup' univ_nonempty fun x =>
        (cycleModel s).meanPay (b s) x +
          ∑ o : Bool, (cycleModel s).obsProb (b s) x o *
            W_cycle n (!s) (Function.update b s ((cycleModel s).post (b s) x o))

/-- Executed policy value on the decoupled 2-place cycle `s' = !s`. -/
noncomputable def V_cycle (π : ℕ → Bool → (Bool → Belief Bool) → Bool) :
    ℕ → Bool → (Bool → Belief Bool) → ℝ
  | 0, _, _ => 0
  | n + 1, s, b =>
      let x := π n s b
      (cycleModel s).meanPay (b s) x +
        ∑ o : Bool, (cycleModel s).obsProb (b s) x o *
          V_cycle π n (!s) (Function.update b s ((cycleModel s).post (b s) x o))

lemma zeroPlace_meanPay (b : Belief Bool) (x : Bool) : zeroPlaceModel.meanPay b x = 0 := by
  simp [EpisodicBayesModel.meanPay, zeroPlaceModel]

lemma zeroPlace_obsProb (b : Belief Bool) (x o : Bool) :
    zeroPlaceModel.obsProb b x o = if o = false then 1 else 0 := by
  unfold EpisodicBayesModel.obsProb zeroPlaceModel
  have hsum := b.sum_one
  rw [Fintype.sum_bool] at hsum
  cases o <;> simp [hsum]

lemma W_cycle_true_succ (n : ℕ) (b : Bool → Belief Bool) :
    W_cycle (n + 1) true b =
      W_cycle n false (Function.update b true (zeroPlaceModel.post (b true) false false)) := by
  have hzero_post : ∀ x : Bool, zeroPlaceModel.post (b true) x false = b true := fun x => by
    ext ω
    have hobs : zeroPlaceModel.obsProb (b true) x false = 1 := by simp [zeroPlace_obsProb]
    rw [EpisodicBayesModel.post]
    simp only [hobs, one_ne_zero, ↓reduceDIte, div_one]
    simp [zeroPlaceModel]
  have hupd : ∀ x : Bool, Function.update b true (zeroPlaceModel.post (b true) x false) = b := fun x => by
    rw [hzero_post x]; exact Function.update_eq_self true b
  have hterm : ∀ x : Bool,
      (cycleModel true).meanPay (b true) x +
        ∑ o : Bool, (cycleModel true).obsProb (b true) x o *
          W_cycle n false (Function.update b true ((cycleModel true).post (b true) x o)) =
      W_cycle n false b := fun x => by
    simp only [cycleModel, ↓reduceIte, zeroPlace_meanPay, zero_add, zeroPlace_obsProb]
    simp [hupd x]
  rw [W_cycle]
  simp only [Bool.not_true]
  simp_rw [hterm]
  rw [hupd false]
  apply le_antisymm
  · exact sup'_le univ_nonempty _ fun _ _ => le_rfl
  · exact le_sup' (f := fun _ : Bool => W_cycle n false b) (mem_univ false)

lemma W_cycle_eq_barrier :
    ∀ k : ℕ,
      (∀ b : Bool → Belief Bool, W_cycle (2 * k) false b = barrierModel.W k (b false)) ∧
      (∀ b : Bool → Belief Bool, W_cycle (2 * k + 1) false b = barrierModel.W (k + 1) (b false))
  | 0 => ⟨fun b => by simp [W_cycle, EpisodicBayesModel.W_zero],
          fun b => by
            rw [W_cycle]
            simp only [Nat.zero_add, W_cycle, mul_zero, sum_const_zero, add_zero,
              cycleModel, Bool.false_eq_true, ↓reduceIte]
            apply le_antisymm
            · refine sup'_le univ_nonempty _ fun x _ => ?_
              have h := barrierModel.W_succ_ge 0 (b false) x
              simpa [EpisodicBayesModel.after, EpisodicBayesModel.W_zero] using h
            · obtain ⟨x, hx⟩ := barrierModel.exists_optAct 0 (b false)
              have h : barrierModel.W 1 (b false) = barrierModel.meanPay (b false) x := by
                simpa [EpisodicBayesModel.after, EpisodicBayesModel.W_zero] using hx.symm
              rw [h]
              exact le_sup' (f := fun x' => barrierModel.meanPay (b false) x') (mem_univ x)⟩
  | k + 1 => by
      have hih := W_cycle_eq_barrier k
      have heven : ∀ b : Bool → Belief Bool,
          W_cycle (2 * (k + 1)) false b = barrierModel.W (k + 1) (b false) := by
        intro b
        have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
        rw [h2, W_cycle]
        simp only [Bool.not_false, cycleModel, Bool.false_eq_true, ↓reduceIte]
        have hstep : ∀ x : Bool,
            barrierModel.meanPay (b false) x +
              ∑ o : Bool, barrierModel.obsProb (b false) x o *
                W_cycle (2 * k + 1) true (Function.update b false (barrierModel.post (b false) x o)) =
            barrierModel.meanPay (b false) x + barrierModel.after (barrierModel.W k) (b false) x := by
          intro x
          congr 1
          unfold EpisodicBayesModel.after
          refine sum_congr rfl fun o _ => ?_
          rw [W_cycle_true_succ (2 * k), hih.1]
          have hupd : Function.update (Function.update b false (barrierModel.post (b false) x o)) true
              (zeroPlaceModel.post (Function.update b false (barrierModel.post (b false) x o) true) false false) false =
              barrierModel.post (b false) x o := by simp
          rw [hupd]
        simp_rw [hstep]
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => barrierModel.W_succ_ge k (b false) x
        · obtain ⟨x, hx⟩ := barrierModel.exists_optAct k (b false)
          rw [← hx]
          exact le_sup' (f := fun x' => barrierModel.meanPay (b false) x' +
            barrierModel.after (barrierModel.W k) (b false) x') (mem_univ x)
      refine ⟨heven, fun b => ?_⟩
      have h2 : 2 * (k + 1) + 1 = (2 * (k + 1)) + 1 := rfl
      rw [h2, W_cycle]
      simp only [Bool.not_false, cycleModel, Bool.false_eq_true, ↓reduceIte]
      have hstep : ∀ x : Bool,
          barrierModel.meanPay (b false) x +
            ∑ o : Bool, barrierModel.obsProb (b false) x o *
              W_cycle (2 * (k + 1)) true (Function.update b false (barrierModel.post (b false) x o)) =
          barrierModel.meanPay (b false) x + barrierModel.after (barrierModel.W (k + 1)) (b false) x := by
        intro x
        congr 1
        unfold EpisodicBayesModel.after
        refine sum_congr rfl fun o _ => ?_
        have h2' : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
        rw [h2', W_cycle_true_succ (2 * k + 1), hih.2]
        have hupd : Function.update (Function.update b false (barrierModel.post (b false) x o)) true
            (zeroPlaceModel.post (Function.update b false (barrierModel.post (b false) x o) true) false false) false =
            barrierModel.post (b false) x o := by simp
        rw [hupd]
      simp_rw [hstep]
      apply le_antisymm
      · refine sup'_le univ_nonempty _ fun x _ => barrierModel.W_succ_ge (k + 1) (b false) x
      · obtain ⟨x, hx⟩ := barrierModel.exists_optAct (k + 1) (b false)
        rw [← hx]
        exact le_sup' (f := fun x' => barrierModel.meanPay (b false) x' +
          barrierModel.after (barrierModel.W (k + 1)) (b false) x') (mem_univ x)

/-- Lead's candidate local memory `κ_local`: reads ONLY the belief / lived rows at the present
    place `s`. -/
def kappaLocal (s : Bool) (b : Bool → Belief Bool) : Bool × Belief Bool := (s, b s)

/-- 1-step Bellman Q-value using ANY critic `V_loc` that reads `(s', κ'_local(s'))` at the next
    place `s' = !s`. -/
noncomputable def Q_1step (V_loc : ℕ → Bool × Belief Bool → ℝ) (h : ℕ)
    (s : Bool) (b : Bool → Belief Bool) (x : Bool) : ℝ :=
  (cycleModel s).meanPay (b s) x +
    ∑ o : Bool, (cycleModel s).obsProb (b s) x o *
      V_loc h (kappaLocal (!s) (Function.update b s ((cycleModel s).post (b s) x o)))

/-- **Theorem 3A (Local-Memory 1-Step TD Blindness Theorem):**
    Even in the ideal decoupled 2-place cycle `false ↔ true` (where EVERY premise of Part (b)
    holds and `false` returns every 2 steps):
    1. For EVERY critic `V_loc : ℕ → Bool × Belief Bool → ℝ` and EVERY horizon `h`,
       `Q_1step V_loc h false b true - Q_1step V_loc h false b false = -1 < 0`
       whenever `b false = fairPrior`, because stepping to `true` reads `κ'_local(true) = (true, b true)`
       identically under both actions!
    2. Consequently, EVERY policy `π` greedy in `Q_1step V_loc` chooses `false` forever at `false`,
       earns `V_cycle π n false b = 0` at every horizon `n`, and suffers linear regret
       `W_cycle (2 * (k + 4)) false b - V_cycle π (2 * (k + 4)) false b = (k + 1) / 2`! -/
theorem local_memory_td_is_myopic (V_loc : ℕ → Bool × Belief Bool → ℝ) :
    (∀ (h : ℕ) (b : Bool → Belief Bool), b false = fairPrior →
      Q_1step V_loc h false b true - Q_1step V_loc h false b false = -1) ∧
    (∀ (π : ℕ → Bool → (Bool → Belief Bool) → Bool),
      (∀ h s b x, Q_1step V_loc h s b x ≤ Q_1step V_loc h s b (π h s b)) →
      (∀ n b, b false = fairPrior → V_cycle π n false b = 0) ∧
      (∀ k b, b false = fairPrior →
        W_cycle (2 * (k + 4)) false b - V_cycle π (2 * (k + 4)) false b =
          ((k + 1 : ℕ) : ℝ) / 2)) := by
  have hgap : ∀ (h : ℕ) (b : Bool → Belief Bool), b false = fairPrior →
      Q_1step V_loc h false b true - Q_1step V_loc h false b false = -1 := by
    intro h b hb
    unfold Q_1step kappaLocal
    simp only [cycleModel, Bool.false_eq_true, ↓reduceIte, Bool.not_false, hb]
    have hupd_true : ∀ a o, Function.update b false (barrierModel.post fairPrior a o) true = b true :=
      fun _ _ => by simp
    simp_rw [hupd_true, ← sum_mul, barrierModel.obsProb_sum_one, one_mul]
    have hm_t : barrierModel.meanPay fairPrior true = -1 := by
      unfold EpisodicBayesModel.meanPay barrierModel fairPrior; simp; norm_num
    have hm_f : barrierModel.meanPay fairPrior false = 0 := by
      unfold EpisodicBayesModel.meanPay barrierModel fairPrior; simp
    rw [hm_t, hm_f]; ring
  refine ⟨hgap, fun π hπ => ?_⟩
  have hchoose_false : ∀ h b, b false = fairPrior → π h false b = false := by
    intro h b hb
    have hle := hπ h false b false
    cases hact : π h false b with
    | false => rfl
    | true =>
        rw [hact] at hle
        linarith [hgap h b hb]
  have hV_zero : ∀ n : ℕ,
      (∀ b, b false = fairPrior → V_cycle π n false b = 0) ∧
      (∀ b, b false = fairPrior → V_cycle π n true b = 0) := by
    intro n
    induction n with
    | zero => exact ⟨fun _ _ => rfl, fun _ _ => rfl⟩
    | succ n ih =>
        constructor
        · intro b hb
          rw [V_cycle]
          dsimp only
          rw [hchoose_false n b hb]
          simp only [cycleModel, Bool.false_eq_true, ↓reduceIte, Bool.not_false, hb]
          have hm_f : barrierModel.meanPay fairPrior false = 0 := by
            unfold EpisodicBayesModel.meanPay barrierModel fairPrior; simp
          have hobs_f : ∀ o : Bool, barrierModel.obsProb fairPrior false o = if o = false then 1 else 0 :=
            fun o => by unfold EpisodicBayesModel.obsProb barrierModel fairPrior; cases o <;> simp
          have hpost_f : barrierModel.post fairPrior false false = fairPrior := by
            ext ω
            have ho : barrierModel.obsProb fairPrior false false = 1 := by simp [hobs_f]
            rw [EpisodicBayesModel.post]
            simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
            simp [barrierModel]
          rw [hm_f, zero_add]
          simp_rw [hobs_f]
          simp only [Fintype.sum_bool, ↓reduceIte, one_mul, Bool.true_eq_false, zero_mul, zero_add]
          rw [hpost_f]
          exact ih.2 _ (by simp)
        · intro b hb
          rw [V_cycle]
          dsimp only
          simp only [cycleModel, ↓reduceIte, Bool.not_true, zeroPlace_meanPay, zero_add, zeroPlace_obsProb]
          simp only [Fintype.sum_bool, ↓reduceIte, one_mul, Bool.true_eq_false, zero_mul, zero_add]
          exact ih.1 _ (by simp [hb])
  refine ⟨fun n b hb => (hV_zero n).1 b hb, fun k b hb => ?_⟩
  rw [(hV_zero (2 * (k + 4))).1 b hb, sub_zero, (W_cycle_eq_barrier (k + 4)).1 b, hb]
  have hbar := (activation_horizon_barrier.2.1 (k + 4) (by omega)).1
  have hgp : barrierModel.greedyPay fairPrior = 0 := by
    unfold EpisodicBayesModel.greedyPay EpisodicBayesModel.meanPay barrierModel fairPrior
    apply le_antisymm
    · refine sup'_le univ_nonempty _ fun x _ => by cases x <;> simp
    · have h0 := le_sup' (f := fun x : Bool => ∑ ω : Bool,
        (if ω then (1 / 2 : ℝ) else 1 / 2) * (if x then if ω then 1 else -3 else 0)) (mem_univ false)
      simp at h0 ⊢
  unfold EpisodicBayesModel.G at hbar
  rw [hgp, mul_zero, sub_zero] at hbar
  rw [hbar]
  push_cast
  ring

/-- **Exact Item-29 Diagnosis (`local_memory_pushTV_one_at_B`):**
    At place `true` (`B`), the two full belief states `(true, b₁)` with `b₁ false = pointBelief true`
    and `(true, b₂)` with `b₂ false = pointBelief false` (and `b₁ true = b₂ true`) have identical
    `kappaLocal`, yet their next-step `kappaLocal` distributions are disjoint Dirac masses
    (`(false, pointBelief true)` vs `(false, pointBelief false)`), i.e., `pushTV = 1`! -/
theorem local_memory_pushTV_one_at_B (b_B : Belief Bool) :
    let b₁ : Bool → Belief Bool := fun s => if s then b_B else pointBelief true
    let b₂ : Bool → Belief Bool := fun s => if s then b_B else pointBelief false
    kappaLocal true b₁ = kappaLocal true b₂ ∧
    kappaLocal false b₁ ≠ kappaLocal false b₂ := by
  dsimp only [kappaLocal]
  refine ⟨rfl, fun h => ?_⟩
  have hb := congrArg (fun p : Bool × Belief Bool => p.2.p true) h
  simp [pointBelief] at hb

/-- **Theorem 3B (Next-Visit Local Backup Recovers Exact Optimality in the Decoupled Cycle):**
    In the exact same decoupled 2-place cycle, replacing the next-place target `V_loc h (!s, b' (!s))`
    by the **next-visit local target** `V_ret (m - 1) (s, b' s)` (matching place `s` after the row —
    equivalent to backing up along lived returns to `s` with place-`s` pay only) yields a policy
    `π_ret` factoring strictly through `(remaining visits to s, kappaLocal s b)` that wakes up
    exploration (`π_ret` picks `true` at `false` for all `m ≥ 3`, i.e. `m + 1 ≥ 4` total visits to
    `false`) and achieves exact Bayes-optimal value `V_cycle π_ret (2 * k) false b = W_cycle (2 * k) false b`
    for EVERY `k : ℕ`!
    *Scope:* This establishes Bellman-graph / representational sufficiency (contrasted against
    Theorem 3A's universal impossibility across *every* `V_loc`, oracle or not); replacing global `h`
    by local remaining visits `m` still requires knowing visit counts (which break under visitation
    coupling `W_steer`), and next-visit backups do not by themselves cure `TwoLooks` unlived-way
    collapse without a carry-over law. -/
theorem local_return_backup_recovers_opt :
    let Q_ret : ℕ → Bool × Belief Bool → Bool → ℝ := fun m p x =>
      (cycleModel p.1).meanPay p.2 x +
        (cycleModel p.1).after ((cycleModel p.1).W m) p.2 x
    ∃ act : ℕ → Bool × Belief Bool → Bool,
      (∀ m p x, Q_ret m p x ≤ Q_ret m p (act m p)) ∧
      (∀ m : ℕ, 3 ≤ m → act m (false, fairPrior) = true) ∧
      (let π_ret : ℕ → Bool → (Bool → Belief Bool) → Bool := fun n s b =>
         act (n / 2) (kappaLocal s b)
       ∀ k b, V_cycle π_ret (2 * k) false b = W_cycle (2 * k) false b) := by
  dsimp only
  have hex : ∀ (m : ℕ) (p : Bool × Belief Bool),
      ∃ a : Bool, ∀ x : Bool,
        (cycleModel p.1).meanPay p.2 x + (cycleModel p.1).after ((cycleModel p.1).W m) p.2 x ≤
        (cycleModel p.1).meanPay p.2 a + (cycleModel p.1).after ((cycleModel p.1).W m) p.2 a := by
    intro m p
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty
      (fun x : Bool => (cycleModel p.1).meanPay p.2 x + (cycleModel p.1).after ((cycleModel p.1).W m) p.2 x)
    exact ⟨a, fun x => by
      rw [← ha]
      exact le_sup' (f := fun x' : Bool =>
        (cycleModel p.1).meanPay p.2 x' + (cycleModel p.1).after ((cycleModel p.1).W m) p.2 x')
        (mem_univ x)⟩
  choose act hact using hex
  -- Verify `act m (false, fairPrior) = true` for `m ≥ 3`
  have hwake : ∀ m : ℕ, 3 ≤ m → act m (false, fairPrior) = true := by
    intro m hm
    have hq_true : barrierModel.meanPay fairPrior true +
        barrierModel.after (barrierModel.W m) fairPrior true = ((m : ℝ) - 2) / 2 := by
      have hm_t : barrierModel.meanPay fairPrior true = -1 := by
        unfold EpisodicBayesModel.meanPay barrierModel fairPrior; simp; norm_num
      have hobs_t : ∀ o : Bool, barrierModel.obsProb fairPrior true o = 1 / 2 := fun o => by
        unfold EpisodicBayesModel.obsProb barrierModel fairPrior; cases o <;> simp
      have hpost_t : ∀ o : Bool, barrierModel.post fairPrior true o = pointBelief o := fun o => by
        ext ω
        have ho : barrierModel.obsProb fairPrior true o = 1 / 2 := hobs_t o
        rw [EpisodicBayesModel.post]
        simp only [ho]
        have hne : (1 / 2 : ℝ) ≠ 0 := by norm_num
        simp only [hne, ↓reduceDIte]
        cases o <;> cases ω <;> simp [barrierModel, fairPrior, pointBelief]
      have hW_pt : ∀ L : ℕ, barrierModel.W L (pointBelief true) = (L : ℝ) := by
        intro L; induction L with
        | zero => simp [EpisodicBayesModel.W_zero]
        | succ L ih =>
            apply le_antisymm
            · obtain ⟨x, hx⟩ := barrierModel.exists_optAct L (pointBelief true)
              rw [← hx]
              have hpost_eq : ∀ o, barrierModel.obsProb (pointBelief true) x o ≠ 0 →
                  barrierModel.post (pointBelief true) x o = pointBelief true := fun o ho => by
                ext ω
                rw [EpisodicBayesModel.post]
                simp only [ho, ↓reduceDIte]
                cases ω
                · simp [pointBelief]
                · have h1 : barrierModel.obsProb (pointBelief true) x o =
                      barrierModel.lik true x o := by
                    unfold EpisodicBayesModel.obsProb pointBelief; simp
                  have hne_lik : barrierModel.lik true x o ≠ 0 := h1 ▸ ho
                  rw [h1]; simp [pointBelief, hne_lik]
              have haft : ∑ o, barrierModel.obsProb (pointBelief true) x o *
                  barrierModel.W L (barrierModel.post (pointBelief true) x o) = (L : ℝ) := by
                have hterm : ∀ o, barrierModel.obsProb (pointBelief true) x o *
                    barrierModel.W L (barrierModel.post (pointBelief true) x o) =
                    barrierModel.obsProb (pointBelief true) x o * (L : ℝ) := fun o => by
                  by_cases ho : barrierModel.obsProb (pointBelief true) x o = 0
                  · simp [ho]
                  · rw [hpost_eq o ho, ih]
                simp_rw [hterm, ← sum_mul, barrierModel.obsProb_sum_one, one_mul]
              have hm_le : barrierModel.meanPay (pointBelief true) x ≤ 1 := by
                cases x <;> simp [EpisodicBayesModel.meanPay, barrierModel, pointBelief]
              push_cast; linarith
            · have hge := barrierModel.W_succ_ge L (pointBelief true) true
              have hm1 : barrierModel.meanPay (pointBelief true) true = 1 := by
                simp [EpisodicBayesModel.meanPay, barrierModel, pointBelief]
              have hobs1 : ∀ o, barrierModel.obsProb (pointBelief true) true o = if o = true then 1 else 0 :=
                fun o => by unfold EpisodicBayesModel.obsProb barrierModel pointBelief; cases o <;> simp
              have hp1 : barrierModel.post (pointBelief true) true true = pointBelief true := by
                ext ω
                have ho : barrierModel.obsProb (pointBelief true) true true = 1 := by simp [hobs1]
                rw [EpisodicBayesModel.post]
                simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
                cases ω <;> simp [barrierModel, pointBelief]
              have haft : ∑ o, barrierModel.obsProb (pointBelief true) true o *
                  barrierModel.W L (barrierModel.post (pointBelief true) true o) = (L : ℝ) := by
                simp_rw [hobs1]; simp [hp1, ih]
              push_cast; linarith
      have hW_pf : ∀ L : ℕ, barrierModel.W L (pointBelief false) = 0 := by
        intro L; induction L with
        | zero => simp [EpisodicBayesModel.W_zero]
        | succ L ih =>
            apply le_antisymm
            · obtain ⟨x, hx⟩ := barrierModel.exists_optAct L (pointBelief false)
              rw [← hx]
              have hpost_eq : ∀ o, barrierModel.obsProb (pointBelief false) x o ≠ 0 →
                  barrierModel.post (pointBelief false) x o = pointBelief false := fun o ho => by
                ext ω
                rw [EpisodicBayesModel.post]
                simp only [ho, ↓reduceDIte]
                cases ω
                · have h1 : barrierModel.obsProb (pointBelief false) x o =
                      barrierModel.lik false x o := by
                    unfold EpisodicBayesModel.obsProb pointBelief; simp
                  have hne_lik : barrierModel.lik false x o ≠ 0 := h1 ▸ ho
                  rw [h1]; simp [pointBelief, hne_lik]
                · simp [pointBelief]
              have haft : ∑ o, barrierModel.obsProb (pointBelief false) x o *
                  barrierModel.W L (barrierModel.post (pointBelief false) x o) = 0 := by
                refine sum_eq_zero fun o _ => ?_
                by_cases ho : barrierModel.obsProb (pointBelief false) x o = 0
                · simp [ho]
                · rw [hpost_eq o ho, ih, mul_zero]
              have hm_le : barrierModel.meanPay (pointBelief false) x ≤ 0 := by
                cases x <;> simp [EpisodicBayesModel.meanPay, barrierModel, pointBelief]
              linarith
            · have hge := barrierModel.W_succ_ge L (pointBelief false) false
              have hm0 : barrierModel.meanPay (pointBelief false) false = 0 := by
                simp [EpisodicBayesModel.meanPay, barrierModel, pointBelief]
              have hobs0 : ∀ o, barrierModel.obsProb (pointBelief false) false o = if o = false then 1 else 0 :=
                fun o => by unfold EpisodicBayesModel.obsProb barrierModel pointBelief; cases o <;> simp
              have hp0 : barrierModel.post (pointBelief false) false false = pointBelief false := by
                ext ω
                have ho : barrierModel.obsProb (pointBelief false) false false = 1 := by simp [hobs0]
                rw [EpisodicBayesModel.post]
                simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
                cases ω <;> simp [barrierModel, pointBelief]
              have haft : ∑ o, barrierModel.obsProb (pointBelief false) false o *
                  barrierModel.W L (barrierModel.post (pointBelief false) false o) = 0 := by
                simp_rw [hobs0]; simp [hp0, ih]
              linarith
      unfold EpisodicBayesModel.after
      simp_rw [hobs_t, hpost_t, Fintype.sum_bool, hW_pt, hW_pf]
      rw [hm_t]; ring
    have hq_false : barrierModel.meanPay fairPrior false +
        barrierModel.after (barrierModel.W m) fairPrior false = barrierModel.W m fairPrior := by
      have hm_f : barrierModel.meanPay fairPrior false = 0 := by
        unfold EpisodicBayesModel.meanPay barrierModel fairPrior; simp
      have hobs_f : ∀ o, barrierModel.obsProb fairPrior false o = if o = false then 1 else 0 := fun o => by
        unfold EpisodicBayesModel.obsProb barrierModel fairPrior; cases o <;> simp
      have hpost_f : barrierModel.post fairPrior false false = fairPrior := by
        ext ω
        have ho : barrierModel.obsProb fairPrior false false = 1 := by simp [hobs_f]
        rw [EpisodicBayesModel.post]
        simp only [ho, one_ne_zero, ↓reduceDIte, div_one]
        simp [barrierModel]
      unfold EpisodicBayesModel.after; simp_rw [hobs_f]; simp [hm_f, hpost_f]
    have hW_m : barrierModel.W m fairPrior = max 0 (((m : ℝ) - 3) / 2) := by
      have hgp : barrierModel.greedyPay fairPrior = 0 := by
        unfold EpisodicBayesModel.greedyPay EpisodicBayesModel.meanPay barrierModel fairPrior
        apply le_antisymm
        · refine sup'_le univ_nonempty _ fun x _ => by cases x <;> simp
        · have h0 := le_sup' (f := fun x : Bool => ∑ ω : Bool,
            (if ω then (1 / 2 : ℝ) else 1 / 2) * (if x then if ω then 1 else -3 else 0)) (mem_univ false)
          simp at h0 ⊢
      by_cases hm3 : m = 3
      · subst hm3
        have h3 := activation_horizon_barrier.1 3 (by omega)
        unfold EpisodicBayesModel.G at h3; rw [hgp, mul_zero, sub_zero] at h3
        rw [h3]; norm_num
      · have hm4 : 4 ≤ m := by omega
        have hk := (activation_horizon_barrier.2.1 m hm4).1
        unfold EpisodicBayesModel.G at hk; rw [hgp, mul_zero, sub_zero] at hk
        rw [hk]
        have hmr : (4 : ℝ) ≤ m := by exact_mod_cast hm4
        rw [max_eq_right (by linarith)]
    have hlt : barrierModel.meanPay fairPrior false +
        barrierModel.after (barrierModel.W m) fairPrior false <
        barrierModel.meanPay fairPrior true +
        barrierModel.after (barrierModel.W m) fairPrior true := by
      rw [hq_false, hq_true, hW_m]
      have hm3 : (3 : ℝ) ≤ m := by exact_mod_cast hm
      exact max_lt (by linarith) (by linarith)
    have hle := hact m (false, fairPrior) true
    simp only [cycleModel, Bool.false_eq_true, ↓reduceIte] at hle
    cases ha : act m (false, fairPrior) with
    | true => rfl
    | false => rw [ha] at hle; linarith
  -- Verify `V_cycle π_ret (2 * k) false b = W_cycle (2 * k) false b`
  let π_ret : ℕ → Bool → (Bool → Belief Bool) → Bool := fun n s b => act (n / 2) (kappaLocal s b)
  have hopt : ∀ k : ℕ, ∀ b : Bool → Belief Bool,
      V_cycle π_ret (2 * k) false b = barrierModel.W k (b false) := by
    intro k
    induction k with
    | zero => intro b; simp [V_cycle, EpisodicBayesModel.W_zero]
    | succ k ih =>
        intro b
        have h2 : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
        have hx : π_ret (2 * k + 1) false b = act k (false, b false) := by
          dsimp only [π_ret, kappaLocal]
          rw [show (2 * k + 1) / 2 = k by omega]
        rw [h2, V_cycle]
        dsimp only
        rw [hx]
        simp only [cycleModel, Bool.false_eq_true, ↓reduceIte, Bool.not_false]
        have hnext : ∀ o : Bool,
            V_cycle π_ret (2 * k + 1) true
              (Function.update b false (barrierModel.post (b false) (act k (false, b false)) o)) =
            barrierModel.W k (barrierModel.post (b false) (act k (false, b false)) o) := by
          intro o
          rw [V_cycle]
          dsimp only
          simp only [cycleModel, ↓reduceIte, Bool.not_true]
          rw [zeroPlace_meanPay, zero_add]
          simp_rw [zeroPlace_obsProb]
          simp only [Fintype.sum_bool, ↓reduceIte, one_mul, Bool.true_eq_false, zero_mul, zero_add]
          rw [ih]
          simp
        simp_rw [hnext]
        have hbell : barrierModel.meanPay (b false) (act k (false, b false)) +
            barrierModel.after (barrierModel.W k) (b false) (act k (false, b false)) =
            barrierModel.W (k + 1) (b false) := by
          apply le_antisymm
          · exact barrierModel.W_succ_ge k (b false) (act k (false, b false))
          · obtain ⟨x, hx⟩ := barrierModel.exists_optAct k (b false)
            rw [← hx]
            simpa [cycleModel, EpisodicBayesModel.after] using hact k (false, b false) x
        exact hbell
  refine ⟨act, hact, hwake, fun k b => ?_⟩
  rw [hopt k b, (W_cycle_eq_barrier k).1 b]

end LocalMemoryTD

end LocalMemoryRecurrence
end SelfBootstrapRegret

#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.E_indep_U_local_mean
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.E_indep_U_mixed_mean
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.E_indep_U_local_var
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.E_indep_U_mixed_var
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.local_snr_eq_N_mul_single
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.mixed_snr_le_noise_cap
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.mixed_snr_le_cross_signal_cap
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.mixed_snr_le_single_of_kurtosis
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.general_mix_ols_mse
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.partial_mix_ols_mse
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.causal_later_ols_mse
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.mixed_ols_mse_eq_single
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.local_ols_mse_eq_div_N
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.decoupled_multiplace_additivity
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.decoupled_action_contrast_local
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.visitation_coupling_breaks_local
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.shared_world_breaks_local
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.local_memory_td_is_myopic
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.local_memory_pushTV_one_at_B
#print axioms SelfBootstrapRegret.LocalMemoryRecurrence.local_return_backup_recovers_opt
