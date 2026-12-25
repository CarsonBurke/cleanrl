import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.Continuous
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
Softmax policy `p` on finitely many behaviors, logits linear in features `φ`, so the kernel is
`K x y = ⟪φ x, φ y⟫` (every PSD kernel has this form). `rate` is `d log p / dt` under gradient ascent
on expected return. A VALLEY is a policy at which the unique best behavior has negative rate.
-/

open Finset Real
open scoped InnerProductSpace

namespace KernelTheory

variable {X E : Type*} [Fintype X] [NormedAddCommGroup E] [InnerProductSpace ℝ E]

noncomputable def mean (p R : X → ℝ) : ℝ := ∑ y, p y * R y
noncomputable def meanφ (p : X → ℝ) (φ : X → E) : E := ∑ y, p y • φ y
/-- Covariance of features with return: the policy gradient. -/
noncomputable def grad (p R : X → ℝ) (φ : X → E) : E := ∑ y, (p y * (R y - mean p R)) • φ y
noncomputable def rate (p R : X → ℝ) (φ : X → E) (x : X) : ℝ := ⟪φ x - meanφ p φ, grad p R φ⟫_ℝ

theorem adv_sum_zero (p R : X → ℝ) (h1 : ∑ y, p y = 1) : ∑ y, p y * (R y - mean p R) = 0 := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, h1, one_mul]
  exact sub_self _

/-- K1. Kernel form, including the normalisation term. -/
theorem rate_eq_kernel (p R : X → ℝ) (φ : X → E) (x : X) :
    rate p R φ x = ∑ y, ⟪φ x, φ y⟫_ℝ * (p y * (R y - mean p R)) -
      ∑ z, p z * ∑ y, ⟪φ z, φ y⟫_ℝ * (p y * (R y - mean p R)) := by
  simp only [rate, meanφ, inner_sub_left, sum_inner, real_inner_smul_left]
  simp only [grad, inner_sum, real_inner_smul_right]
  simp only [mul_comm]

/-- K2. Return itself always rises, valley or not. -/
theorem return_rises (p R : X → ℝ) (φ : X → E) (h1 : ∑ y, p y = 1) :
    ∑ x, (p x * (R x - mean p R)) * rate p R φ x = ‖grad p R φ‖ ^ 2 := by
  have e : ∀ g : E, ⟪grad p R φ, g⟫_ℝ = ∑ x, (p x * (R x - mean p R)) * ⟪φ x, g⟫_ℝ := by
    intro g; simp only [grad, sum_inner, real_inner_smul_left]
  have h : ∑ x, (p x * (R x - mean p R)) * rate p R φ x =
      ⟪grad p R φ, grad p R φ⟫_ℝ - (∑ x, p x * (R x - mean p R)) * ⟪meanφ p φ, grad p R φ⟫_ℝ := by
    rw [e, sum_mul, ← sum_sub_distrib]
    exact sum_congr rfl fun x _ => by rw [rate, inner_sub_left, mul_sub]
  rw [h, adv_sum_zero p R h1, zero_mul, sub_zero, real_inner_self_eq_norm_sq]

/-- K3. If the network cannot tell the other behaviors apart, the best one never falls. -/
theorem no_valley_if_rest_identical (p R : X → ℝ) (φ : X → E) (s : X) (c : E)
    (hp : ∀ x, 0 ≤ p x) (h1 : ∑ y, p y = 1) (hbest : ∀ x, R x ≤ R s) (hrest : ∀ x, x ≠ s → φ x = c) :
    0 ≤ rate p R φ s := by
  classical
  have hφ : ∀ y, φ y = c + (if y = s then (1:ℝ) else 0) • (φ s - c) := by
    intro y; by_cases h : y = s
    · subst h; simp
    · simp [h, hrest y h]
  have hm : meanφ p φ = c + p s • (φ s - c) := by
    have : meanφ p φ = ∑ y, (p y • c + (if y = s then p y else 0) • (φ s - c)) := by
      refine sum_congr rfl fun y _ => ?_
      conv_lhs => rw [hφ y]
      by_cases h : y = s
      · simp only [h, if_true, one_smul]; module
      · simp [h]
    rw [this, sum_add_distrib, ← sum_smul, ← sum_smul, h1]; simp
  have hg : grad p R φ = (p s * (R s - mean p R)) • (φ s - c) := by
    have : grad p R φ = ∑ y, ((p y * (R y - mean p R)) • c +
        (if y = s then p y * (R y - mean p R) else 0) • (φ s - c)) := by
      refine sum_congr rfl fun y _ => ?_
      conv_lhs => rw [hφ y]
      by_cases h : y = s
      · simp only [h, if_true, one_smul]; module
      · simp [h]
    rw [this, sum_add_distrib, ← sum_smul, ← sum_smul, adv_sum_zero p R h1]; simp
  have hps : p s ≤ 1 := h1 ▸ single_le_sum (fun y _ => hp y) (mem_univ s)
  have hA : 0 ≤ R s - mean p R := by
    have : mean p R ≤ ∑ y, p y * R s := sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (hbest y) (hp y)
    rw [← sum_mul, h1, one_mul] at this; linarith
  have hd : φ s - meanφ p φ = (1 - p s) • (φ s - c) := by rw [hm, sub_smul, one_smul]; abel
  rw [rate, hd, hg, real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq]
  have := hp s
  have : 0 ≤ 1 - p s := by linarith
  positivity

/-- K4. IMPOSSIBILITY. If the network can tell even two other behaviors apart, some full-support policy
and some returns with `s` the unique best make `s` fall. No fixed kernel is valley-free. -/
theorem valley_exists (φ : X → E) (s a b : X) (has : a ≠ s) (hbs : b ≠ s) (hab : φ a ≠ φ b) :
    ∃ p R : X → ℝ, (∀ x, 0 < p x) ∧ ∑ x, p x = 1 ∧ (∀ x, x ≠ s → R x < R s) ∧ rate p R φ s < 0 := by
  classical
  have hne : a ≠ b := fun h => hab (h ▸ rfl)
  -- boundary policy: `q` on `a`, `1 - q` on `b`; returns 2 on `s`, `u` on `a`, `v` on `b`
  let P : ℝ → X → ℝ := fun q y => q * (if y = a then 1 else 0) + (1 - q) * (if y = b then 1 else 0)
  let Q : ℝ → ℝ → X → ℝ := fun u v y => if y = s then 2 else if y = a then u else if y = b then v else 0
  have hP1 : ∀ q, ∑ y, P q y = 1 := by intro q; simp [P, sum_add_distrib, ← mul_sum]
  have hv : ∀ q (ψ : X → E), ∑ y, P q y • ψ y = q • ψ a + (1 - q) • ψ b := by
    intro q ψ; simp [P, add_smul, sum_add_distrib, ite_smul]
  have hr : ∀ q (g : X → ℝ), ∑ y, P q y * g y = q * g a + (1 - q) * g b := by
    intro q g; simp [P, add_mul, sum_add_distrib, ite_mul]
  have hQ : ∀ u v, Q u v a = u ∧ Q u v b = v := by intro u v; simp [Q, has, hbs, hne.symm]
  have hPm : ∀ q, meanφ (P q) φ = q • φ a + (1 - q) • φ b := fun q => hv q φ
  have hPR : ∀ q u v, mean (P q) (Q u v) = q * u + (1 - q) * v := by
    intro q u v; rw [mean, hr, (hQ u v).1, (hQ u v).2]
  have hgr : ∀ q u v, grad (P q) (Q u v) φ = (q * (1 - q) * (u - v)) • (φ a - φ b) := by
    intro q u v
    simp only [grad, hPR, mul_smul (P q _)]
    rw [hv, (hQ u v).1, (hQ u v).2]; module
  let H : ℝ → ℝ := fun q => ⟪φ s - (q • φ a + (1 - q) • φ b), φ a - φ b⟫_ℝ
  have hrate : ∀ q u v, rate (P q) (Q u v) φ s = q * (1 - q) * (u - v) * H q := by
    intro q u v; rw [rate, hPm, hgr, real_inner_smul_right]
  have hpos : 0 < ⟪φ a - φ b, φ a - φ b⟫_ℝ := real_inner_self_pos.mpr (sub_ne_zero.mpr hab)
  have hH : H (1/3) - H (2/3) = (1/3) * ⟪φ a - φ b, φ a - φ b⟫_ℝ := by
    simp only [H, ← inner_sub_left]; rw [← real_inner_smul_left]; congr 1; module
  obtain ⟨q, hq0, hq1, hHq⟩ : ∃ q : ℝ, 0 < q ∧ q < 1 ∧ H q ≠ 0 := by
    by_cases h : H (1/3) = 0
    · exact ⟨2/3, by norm_num, by norm_num, fun h' => by rw [h, h'] at hH; linarith⟩
    · exact ⟨1/3, by norm_num, by norm_num, h⟩
  obtain ⟨u, v, hu, hv, hneg⟩ : ∃ u v : ℝ, u < 2 ∧ v < 2 ∧ rate (P q) (Q u v) φ s < 0 := by
    have hqq : 0 < q * (1 - q) := mul_pos hq0 (by linarith)
    rcases lt_or_gt_of_ne hHq with h | h
    · exact ⟨1, 0, by norm_num, by norm_num, by rw [hrate]; nlinarith [mul_neg_of_pos_of_neg hqq h]⟩
    · exact ⟨0, 1, by norm_num, by norm_num, by rw [hrate]; nlinarith [mul_pos hqq h]⟩
  -- perturb into the interior
  let n : ℝ := Fintype.card X
  have hn : 0 < n := by
    have : Nonempty X := ⟨s⟩
    exact Nat.cast_pos.mpr Fintype.card_pos
  let Pε : ℝ → X → ℝ := fun ε y => (1 - ε) * P q y + ε / n
  have hcont : Continuous fun ε => rate (Pε ε) (Q u v) φ s := by
    simp only [rate, meanφ, grad, mean, Pε]
    exact Continuous.inner (by fun_prop) (by fun_prop)
  have h0 : rate (Pε 0) (Q u v) φ s < 0 := by
    have : Pε 0 = P q := by funext y; simp [Pε]
    rw [this]; exact hneg
  obtain ⟨δ, hδ, hball⟩ := Metric.eventually_nhds_iff.mp (hcont.continuousAt.eventually_lt_const h0)
  let ε := min (δ / 2) (1 / 2)
  have hε : 0 < ε := lt_min (by linarith) (by norm_num)
  have hε1 : ε ≤ 1 / 2 := min_le_right _ _
  refine ⟨Pε ε, Q u v, fun x => ?_, ?_, fun x hx => ?_, hball ?_⟩
  · have hPx : 0 ≤ P q x := by
      have : 0 ≤ 1 - q := by linarith
      simp only [P]; positivity
    have : 0 < ε / n := div_pos hε hn
    have : 0 ≤ (1 - ε) * P q x := mul_nonneg (by linarith) hPx
    simp only [Pε]; linarith
  · simp only [Pε, sum_add_distrib, ← mul_sum, hP1, sum_const, card_univ, nsmul_eq_mul]
    change (1 - ε) * 1 + n * (ε / n) = 1
    field_simp; ring
  · simp only [Q, hx, ite_false, ite_true]
    split_ifs <;> linarith
  · rw [dist_zero_right, norm_of_nonneg hε.le]
    exact lt_of_le_of_lt (min_le_left _ _) (by linarith)

/-- K5a. If return is linear in the features, its weight vector solves the natural-gradient equation. -/
theorem weights_solve_natural (p R : X → ℝ) (φ : X → E) (w : E) (c : ℝ) (h1 : ∑ y, p y = 1)
    (hR : ∀ x, R x = ⟪φ x, w⟫_ℝ + c) :
    (∀ x, ⟪φ x - meanφ p φ, w⟫_ℝ = R x - mean p R) ∧
    ∑ x, (p x * ⟪φ x - meanφ p φ, w⟫_ℝ) • (φ x - meanφ p φ) = grad p R φ := by
  have hm : mean p R = ⟪meanφ p φ, w⟫_ℝ + c := by
    simp only [mean, hR, mul_add, sum_add_distrib, ← sum_mul, h1, one_mul, meanφ, sum_inner,
      real_inner_smul_left]
  have hA : ∀ x, ⟪φ x - meanφ p φ, w⟫_ℝ = R x - mean p R := by
    intro x; rw [inner_sub_left, hm, hR]; ring
  refine ⟨hA, ?_⟩
  simp only [hA, smul_sub, sum_sub_distrib, ← sum_smul, adv_sum_zero p R h1, zero_smul, sub_zero]
  rfl

/-- K5b. With full support EVERY natural-gradient step gives rate = advantage: the kernel cancels, so the
best behavior always rises and the flow is exactly `new ∝ old * exp (η R)`. -/
theorem natural_rate_eq_advantage (p R : X → ℝ) (φ : X → E) (w w' : E) (c : ℝ) (hp : ∀ x, 0 < p x)
    (h1 : ∑ y, p y = 1) (hR : ∀ x, R x = ⟪φ x, w⟫_ℝ + c)
    (hw' : ∑ x, (p x * ⟪φ x - meanφ p φ, w'⟫_ℝ) • (φ x - meanφ p φ) = grad p R φ) (x : X) :
    ⟪φ x - meanφ p φ, w'⟫_ℝ = R x - mean p R := by
  obtain ⟨hA, hw⟩ := weights_solve_natural p R φ w c h1 hR
  have hdiff : ∑ x, (p x * ⟪φ x - meanφ p φ, w' - w⟫_ℝ) • (φ x - meanφ p φ) = 0 := by
    simp only [inner_sub_right, mul_sub, sub_smul, sum_sub_distrib] at *
    rw [hw', hw, sub_self]
  have hsq : ∑ x, p x * ⟪φ x - meanφ p φ, w' - w⟫_ℝ ^ 2 = 0 := by
    have := congrArg (fun v => ⟪v, w' - w⟫_ℝ) hdiff
    simp only [sum_inner, real_inner_smul_left, inner_zero_left] at this
    rw [← this]; exact sum_congr rfl fun x _ => by ring
  have hx := (sum_eq_zero_iff_of_nonneg fun x _ => mul_nonneg (hp x).le (sq_nonneg _)).mp hsq x (mem_univ x)
  have h0 : ⟪φ x - meanφ p φ, w' - w⟫_ℝ = 0 := by
    rcases mul_eq_zero.mp hx with h | h
    · exact absurd h (hp x).ne'
    · exact pow_eq_zero_iff (two_ne_zero) |>.mp h
  rw [inner_sub_right, sub_eq_zero] at h0; rw [h0, hA]

/-- K6. Near success a fixed kernel stalls: the rate is quadratically small in the remaining mass. -/
theorem fixed_kernel_stalls (p R : X → ℝ) (φ : X → E) (s : X) (B D : ℝ) (hp : ∀ x, 0 ≤ p x)
    (h1 : ∑ y, p y = 1) (hB : ∀ x, |R x - mean p R| ≤ B) (hD : ∀ x, ‖φ x - φ s‖ ≤ D) :
    rate p R φ s ≤ (1 - p s) ^ 2 * (B * D ^ 2) := by
  classical
  have hD0 : 0 ≤ D := (norm_nonneg _).trans (hD s)
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB s)
  have hmass : ∑ y ∈ univ.erase s, p y = 1 - p s := by
    rw [← h1, ← add_sum_erase univ p (mem_univ s)]; ring
  have key : ∀ (f : X → ℝ) (C : ℝ), 0 ≤ C → (∀ y, |f y| ≤ p y * C) →
      ‖∑ y, f y • (φ y - φ s)‖ ≤ (1 - p s) * (C * D) := by
    intro f C hC hf
    rw [← add_sum_erase univ _ (mem_univ s), sub_self, smul_zero, zero_add, ← hmass, sum_mul]
    refine (norm_sum_le _ _).trans (sum_le_sum fun y _ => ?_)
    rw [norm_smul, Real.norm_eq_abs, ← mul_assoc]
    exact mul_le_mul (hf y) (hD y) (norm_nonneg _) (mul_nonneg (hp y) hC)
  have hm : φ s - meanφ p φ = -∑ y, p y • (φ y - φ s) := by
    simp only [smul_sub, sum_sub_distrib, ← sum_smul, h1, one_smul, meanφ]; abel
  have hg : grad p R φ = ∑ y, (p y * (R y - mean p R)) • (φ y - φ s) := by
    simp only [smul_sub, sum_sub_distrib, ← sum_smul, adv_sum_zero p R h1, zero_smul, sub_zero]; rfl
  have n1 := key p 1 zero_le_one fun y => by rw [abs_of_nonneg (hp y), mul_one]
  have n2 := key (fun y => p y * (R y - mean p R)) B hB0 fun y => by
    rw [abs_mul, abs_of_nonneg (hp y)]; exact mul_le_mul_of_nonneg_left (hB y) (hp y)
  calc rate p R φ s ≤ ‖φ s - meanφ p φ‖ * ‖grad p R φ‖ := real_inner_le_norm _ _
    _ ≤ ((1 - p s) * (1 * D)) * ((1 - p s) * (B * D)) := by
        rw [hm, norm_neg, hg]
        exact mul_le_mul n1 n2 (norm_nonneg _) ((norm_nonneg _).trans n1)
    _ = _ := by ring

/-- K7. While `s` is untried, its true return has no effect on the update at any behavior. -/
theorem untried_return_is_invisible (p R R' : X → ℝ) (φ : X → E) (s : X) (hs : p s = 0)
    (h : ∀ x, x ≠ s → R x = R' x) (x : X) : rate p R φ x = rate p R' φ x := by
  have e : ∀ y, p y * R y = p y * R' y := by
    intro y; by_cases hy : y = s
    · simp [hy, hs]
    · rw [h y hy]
  have hm : mean p R = mean p R' := sum_congr rfl fun y _ => e y
  have : grad p R φ = grad p R' φ := sum_congr rfl fun y _ => by rw [mul_sub, mul_sub, e, hm]
  rw [rate, rate, this]

/-- Exact exponential update. -/
noncomputable def step (η : ℝ) (R p : X → ℝ) (x : X) : ℝ :=
  p x * exp (η * R x) / ∑ y, p y * exp (η * R y)

theorem step_policy (η : ℝ) (R p : X → ℝ) (hp : ∀ x, 0 < p x) (h1 : ∑ x, p x = 1) :
    (∀ x, 0 < step η R p x) ∧ ∑ x, step η R p x = 1 := by
  have hne : (univ : Finset X).Nonempty := by
    by_contra h; rw [not_nonempty_iff_eq_empty] at h; simp [h] at h1
  have hZ : 0 < ∑ y, p y * exp (η * R y) := sum_pos (fun y _ => mul_pos (hp y) (exp_pos _)) hne
  exact ⟨fun x => div_pos (mul_pos (hp x) (exp_pos _)) hZ, by simp only [step, ← sum_div, div_self hZ.ne']⟩

/-- One step: log-probability gained by the best pays for the regret suffered. -/
theorem step_gain (η D : ℝ) (R p : X → ℝ) (s : X) (hη : 0 < η) (hD : 0 < D) (hp : ∀ x, 0 < p x)
    (h1 : ∑ x, p x = 1) (hR : ∀ x, R x ≤ R s ∧ R s - R x ≤ D) :
    (1 - exp (-(η * D))) / D * (R s - mean p R) ≤ log (step η R p s) - log (p s) := by
  set c := (1 - exp (-(η * D))) / D with hc
  have hpt : ∀ x, exp (η * R x) ≤ exp (η * R s) * (1 - c * (R s - R x)) := by
    intro x
    have ht0 : 0 ≤ (R s - R x) / D := div_nonneg (by linarith [(hR x).1]) hD.le
    have ht1 : (R s - R x) / D ≤ 1 := (div_le_one hD).mpr (hR x).2
    have hconv := convexOn_exp.2 (Set.mem_univ (-(η * D))) (Set.mem_univ 0) ht0
      (sub_nonneg.mpr ht1) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at hconv
    have e1 : (R s - R x) / D * -(η * D) = η * R x - η * R s := by field_simp; ring
    rw [e1, exp_sub, div_le_iff₀ (exp_pos _)] at hconv
    refine hconv.trans_eq ?_
    rw [hc]; field_simp; ring
  have hZle : ∑ y, p y * exp (η * R y) ≤ exp (η * R s) * (1 - c * (R s - mean p R)) := by
    calc _ ≤ ∑ y, p y * (exp (η * R s) * (1 - c * (R s - R y))) :=
          sum_le_sum fun y _ => mul_le_mul_of_nonneg_left (hpt y) (hp y).le
      _ = ∑ y, (exp (η * R s) * (1 - c * R s) * p y + exp (η * R s) * c * (p y * R y)) :=
          sum_congr rfl fun y _ => by ring
      _ = _ := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, h1, mean]; ring
  have hZ : 0 < ∑ y, p y * exp (η * R y) :=
    sum_pos (fun y _ => mul_pos (hp y) (exp_pos _)) ⟨s, mem_univ s⟩
  have hfac : 0 < 1 - c * (R s - mean p R) := by
    by_contra h; push_neg at h
    exact absurd (hZ.trans_le hZle) (not_lt.mpr (mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le h))
  have hlogZ := log_le_log hZ hZle
  rw [log_mul (exp_pos _).ne' hfac.ne', log_exp] at hlogZ
  have := log_le_sub_one_of_pos hfac
  rw [step, log_div (mul_pos (hp s) (exp_pos _)).ne' hZ.ne', log_mul (hp s).ne' (exp_pos _).ne', log_exp]
  linarith

/-- K8. LIFETIME REGRET. However many updates `N` are run, total regret stays below a constant set only by
the starting probability of the best behavior. -/
theorem lifetime_regret (η D : ℝ) (R p₀ : X → ℝ) (s : X) (hη : 0 < η) (hD : 0 < D) (hp : ∀ x, 0 < p₀ x)
    (h1 : ∑ x, p₀ x = 1) (hR : ∀ x, R x ≤ R s ∧ R s - R x ≤ D) (N : ℕ) :
    ∑ k ∈ range N, (R s - mean ((step η R)^[k] p₀) R) ≤ D / (1 - exp (-(η * D))) * log (1 / p₀ s) := by
  have hpol : ∀ k, (∀ x, 0 < (step η R)^[k] p₀ x) ∧ ∑ x, (step η R)^[k] p₀ x = 1 := by
    intro k; induction k with
    | zero => exact ⟨hp, h1⟩
    | succ k ih => rw [Function.iterate_succ_apply']; exact step_policy η R _ ih.1 ih.2
  have hc : 0 < 1 - exp (-(η * D)) := by
    have := exp_lt_exp.mpr (neg_lt_zero.mpr (mul_pos hη hD)); rw [exp_zero] at this; linarith
  have tele : (1 - exp (-(η * D))) / D * ∑ k ∈ range N, (R s - mean ((step η R)^[k] p₀) R) ≤
      log ((step η R)^[N] p₀ s) - log (p₀ s) := by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ, mul_add, Function.iterate_succ_apply']
      have := step_gain η D R _ s hη hD (hpol N).1 (hpol N).2 hR
      linarith
  have hle : log ((step η R)^[N] p₀ s) ≤ 0 :=
    log_nonpos ((hpol N).1 s).le ((hpol N).2 ▸ single_le_sum (fun y _ => ((hpol N).1 y).le) (mem_univ s))
  rw [one_div, log_inv]
  calc _ = D / (1 - exp (-(η * D))) *
        ((1 - exp (-(η * D))) / D * ∑ k ∈ range N, (R s - mean ((step η R)^[k] p₀) R)) := by
          rw [← mul_assoc, div_mul_div_comm, mul_comm D, div_self (mul_pos hc hD).ne', one_mul]
    _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith) (div_pos hD hc).le

/-- K9. If `ρ x` is the prior chance that `x` is best, expected `log (1/p₀)` is least at `p₀ = ρ`,
where it equals the entropy of `ρ`. -/
theorem best_start_is_prior (ρ p : X → ℝ) (hρ : ∀ x, 0 < ρ x) (hp : ∀ x, 0 < p x)
    (h1 : ∑ x, ρ x = 1) (h2 : ∑ x, p x = 1) :
    ∑ x, ρ x * log (1 / ρ x) ≤ ∑ x, ρ x * log (1 / p x) := by
  have : ∑ x, (ρ x * log (1 / ρ x) - ρ x * log (1 / p x)) ≤ ∑ x, (p x - ρ x) := by
    refine sum_le_sum fun x _ => ?_
    have hl := log_le_sub_one_of_pos (div_pos (hp x) (hρ x))
    rw [log_div (hp x).ne' (hρ x).ne'] at hl
    have := mul_le_mul_of_nonneg_left hl (hρ x).le
    rw [one_div, one_div, log_inv, log_inv]
    have e : ρ x * (p x / ρ x - 1) = p x - ρ x := by field_simp [(hρ x).ne']
    linarith
  rw [sum_sub_distrib, sum_sub_distrib, h1, h2] at this
  linarith

/-- K10. The question "which kernel is best" is ill-posed: the one-feature kernel `φ = √c R`, which already
knows the answer, gives rate `c * Var(R) * advantage`, and `c` can be anything. -/
theorem oracle_kernel (p R : X → ℝ) (c : ℝ) (hc : 0 ≤ c) (x : X) :
    rate p R (fun y => √c * R y) x = c * (∑ y, p y * (R y - mean p R) * R y) * (R x - mean p R) := by
  have hm : meanφ p (fun y => √c * R y) = √c * mean p R := by
    simp only [meanφ, mean, smul_eq_mul, mul_sum]; exact sum_congr rfl fun y _ => by ring
  have hg : grad p R (fun y => √c * R y) = √c * ∑ y, p y * (R y - mean p R) * R y := by
    simp only [grad, smul_eq_mul, mul_sum]; exact sum_congr rfl fun y _ => by ring
  rw [rate, hm, hg, real_inner_eq_re_inner, RCLike.inner_apply]
  simp only [conj_trivial, RCLike.re_to_real]
  linear_combination ((∑ y, p y * (R y - mean p R) * R y) * (R x - mean p R)) * (mul_self_sqrt hc)

end KernelTheory

#print axioms KernelTheory.rate_eq_kernel
#print axioms KernelTheory.return_rises
#print axioms KernelTheory.no_valley_if_rest_identical
#print axioms KernelTheory.valley_exists
#print axioms KernelTheory.natural_rate_eq_advantage
#print axioms KernelTheory.fixed_kernel_stalls
#print axioms KernelTheory.untried_return_is_invisible
#print axioms KernelTheory.lifetime_regret
#print axioms KernelTheory.best_start_is_prior
#print axioms KernelTheory.oracle_kernel
