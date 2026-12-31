import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Total loss of a slope with a fixed shape, no noise (REGRET_LINE 521)

Error `e`, row `x`, positive shape `m`, rate `η`:  `e' i = e i - η * m i * x i * (x·e)`.
* `step_drop`: the weighted error falls by `(2η - η² Σ m x²) (x·e)²`, exactly.
* `life_loss_le`: if `η Σ m x² ≤ 1` on every row, then for ANY rows `η Σ_t (x_t·e_t)² ≤ Σ e₀²/m`.
* `sqrt_sum_sq_le`: `(Σ √s_i)² ≤ (Σ 1/(i+1)) (Σ (i+1) s_i)`.
* `shaped_life_bound`: with `m = 1/√s`, `Σ x²/√s ≤ β Σ√s` on every row and unit second moments
  at the start, the total is at most `β (Σ 1/(i+1)) (Σ (i+1) s_i)`.
Not here: that `Σ (i+1) s_i` is a floor for every learner (by hand, Ky Fan).
-/

open Finset

namespace ShapedSlopeLife

variable {k : ℕ}

def read (x e : Fin k → ℝ) : ℝ := ∑ i, x i * e i

noncomputable def step (η : ℝ) (m x e : Fin k → ℝ) : Fin k → ℝ :=
  fun i => e i - η * m i * x i * read x e

noncomputable def weighted (m e : Fin k → ℝ) : ℝ := ∑ i, e i ^ 2 / m i

theorem step_drop (η : ℝ) (m x e : Fin k → ℝ) (hm : ∀ i, 0 < m i) :
    weighted m (step η m x e)
      = weighted m e - (2 * η - η ^ 2 * ∑ i, m i * x i ^ 2) * read x e ^ 2 := by
  have h : ∀ i, (step η m x e i) ^ 2 / m i
      = e i ^ 2 / m i - 2 * η * read x e * (x i * e i)
        + η ^ 2 * read x e ^ 2 * (m i * x i ^ 2) := by
    intro i
    have := (hm i).ne'
    unfold step
    field_simp
    ring
  unfold weighted
  rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_add_distrib, Finset.sum_sub_distrib,
    ← Finset.mul_sum, ← Finset.mul_sum]
  change _ - 2 * η * read x e * read x e + _ = _
  ring

noncomputable def run (η : ℝ) (m : Fin k → ℝ) (x : ℕ → Fin k → ℝ) (e₀ : Fin k → ℝ) : ℕ → Fin k → ℝ
  | 0 => e₀
  | t + 1 => step η m (x t) (run η m x e₀ t)

theorem life_loss_le (η : ℝ) (m : Fin k → ℝ) (x : ℕ → Fin k → ℝ) (e₀ : Fin k → ℝ)
    (hη : 0 ≤ η) (hm : ∀ i, 0 < m i) (hx : ∀ t, η * ∑ i, m i * x t i ^ 2 ≤ 1) (T : ℕ) :
    η * ∑ t ∈ range T, read (x t) (run η m x e₀ t) ^ 2 ≤ weighted m e₀ := by
  have key : ∀ T, η * ∑ t ∈ range T, read (x t) (run η m x e₀ t) ^ 2
      + weighted m (run η m x e₀ T) ≤ weighted m e₀ := by
    intro T
    induction T with
    | zero => simp [run]
    | succ T ih =>
      have hd := step_drop η m (x T) (run η m x e₀ T) hm
      have h1 : 0 ≤ η * (1 - η * ∑ i, m i * x T i ^ 2) * read (x T) (run η m x e₀ T) ^ 2 :=
        mul_nonneg (mul_nonneg hη (by linarith [hx T])) (sq_nonneg _)
      rw [Finset.sum_range_succ]
      change _ + weighted m (step η m (x T) (run η m x e₀ T)) ≤ _
      rw [hd]
      nlinarith [ih, h1]
  have h0 : 0 ≤ weighted m (run η m x e₀ T) :=
    Finset.sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hm i).le
  linarith [key T]

theorem sqrt_sum_sq_le (s : Fin k → ℝ) (hs : ∀ i, 0 ≤ s i) :
    (∑ i, √(s i)) ^ 2
      ≤ (∑ i : Fin k, 1 / ((i : ℝ) + 1)) * ∑ i : Fin k, ((i : ℝ) + 1) * s i := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq univ
    (fun i : Fin k => √(1 / ((i : ℝ) + 1))) (fun i : Fin k => √(((i : ℝ) + 1) * s i))
  have e1 : ∀ i : Fin k, √(1 / ((i : ℝ) + 1)) * √(((i : ℝ) + 1) * s i) = √(s i) := by
    intro i
    have h0 : (0 : ℝ) < (i : ℝ) + 1 := by positivity
    rw [← Real.sqrt_mul (by positivity)]
    congr 1
    field_simp
  have e2 : ∀ i : Fin k, √(1 / ((i : ℝ) + 1)) ^ 2 = 1 / ((i : ℝ) + 1) :=
    fun i => Real.sq_sqrt (by positivity)
  have e3 : ∀ i : Fin k, √(((i : ℝ) + 1) * s i) ^ 2 = ((i : ℝ) + 1) * s i :=
    fun i => Real.sq_sqrt (mul_nonneg (by positivity) (hs i))
  simpa only [e1, e2, e3] using h

/-- Averaged over finitely many equally likely starts `w` with unit second moments. -/
theorem shaped_life_bound {L : ℕ} (hL : 0 < L) (hk : 0 < k) (s : Fin k → ℝ) (hs : ∀ i, 0 < s i)
    (β : ℝ) (hβ : 0 < β) (w : Fin L → Fin k → ℝ)
    (hw : ∀ i, (∑ l, w l i ^ 2) / L = 1) (x : Fin L → ℕ → Fin k → ℝ)
    (hx : ∀ l t, ∑ i, 1 / √(s i) * x l t i ^ 2 ≤ β * ∑ i, √(s i)) (T : ℕ) :
    (∑ l, ∑ t ∈ range T, read (x l t)
        (run (1 / (β * ∑ i, √(s i))) (fun i => 1 / √(s i)) (x l) (w l) t) ^ 2) / L
      ≤ β * ((∑ i : Fin k, 1 / ((i : ℝ) + 1)) * ∑ i : Fin k, ((i : ℝ) + 1) * s i) := by
  have hr : ∀ i, 0 < √(s i) := fun i => Real.sqrt_pos.2 (hs i)
  have : Nonempty (Fin k) := ⟨⟨0, hk⟩⟩
  have hS : 0 < ∑ i, √(s i) := Finset.sum_pos (fun i _ => hr i) univ_nonempty
  have hB : 0 < β * ∑ i, √(s i) := mul_pos hβ hS
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have one : ∀ l, ∑ t ∈ range T, read (x l t)
        (run (1 / (β * ∑ i, √(s i))) (fun i => 1 / √(s i)) (x l) (w l) t) ^ 2
      ≤ (β * ∑ i, √(s i)) * ∑ i, √(s i) * w l i ^ 2 := by
    intro l
    have h := life_loss_le (1 / (β * ∑ i, √(s i))) (fun i => 1 / √(s i)) (x l) (w l)
      (by positivity) (fun i => by have := hr i; positivity)
      (fun t => by rw [one_div, inv_mul_le_iff₀ hB, mul_one]; exact hx l t) T
    rw [one_div_mul_eq_div, div_le_iff₀ hB, mul_comm (weighted _ _)] at h
    refine h.trans (le_of_eq ?_)
    unfold weighted
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [div_div_eq_mul_div, div_one, mul_comm]
  have avg : ∑ l, ∑ i, √(s i) * w l i ^ 2 = L * ∑ i, √(s i) := by
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h := hw i
    rw [div_eq_one_iff_eq hL'.ne'] at h
    rw [← Finset.mul_sum, h, mul_comm]
  rw [div_le_iff₀ hL']
  calc _ ≤ ∑ l, (β * ∑ i, √(s i)) * ∑ i, √(s i) * w l i ^ 2 := Finset.sum_le_sum fun l _ => one l
    _ = β * (∑ i, √(s i)) ^ 2 * L := by rw [← Finset.mul_sum, avg]; ring
    _ ≤ _ := by
      have := sqrt_sum_sq_le s fun i => (hs i).le
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left this hβ.le) hL'.le

end ShapedSlopeLife

#print axioms ShapedSlopeLife.step_drop
#print axioms ShapedSlopeLife.life_loss_le
#print axioms ShapedSlopeLife.shaped_life_bound
