import Mathlib.Tactic

/-!
# Local evidence and evidence about a shared sign

Condition on the other pairs' records. The remaining shared sign T has
mean t. A fresh fair X gives H = T X. The local observations are A = X S
and B = H U with fresh independent sign noises of means r and s.
All probabilities below are for this one conditional experiment. No law for
record selection, sample counts or missing observations is asserted.
-/

namespace TieTransfer
noncomputable section
open Finset

def σ (b : Bool) : ℝ := if b then 1 else -1

@[simp] lemma sign_true : σ true = 1 := rfl
@[simp] lemma sign_false : σ false = -1 := rfl
@[simp] lemma abs_sign (b : Bool) : |σ b| = 1 := by cases b <;> norm_num [σ]

/-- Probability of one sign under a law with mean z. -/
def p (z : ℝ) (b : Bool) := (1 + z * σ b) / 2

lemma p_nonneg {z : ℝ} (hz : |z| ≤ 1) (b : Bool) : 0 ≤ p z b := by
  obtain ⟨hl, hu⟩ := abs_le.mp hz
  cases b <;> norm_num [p, σ] <;> linarith

lemma p_law (z : ℝ) : (∑ b, p z b) = 1 ∧ ∑ b, p z b * σ b = z := by
  simp [p, σ]
  constructor <;> ring

/-- At fixed T these factors are the probabilities of X, S = X A,
and U = T X B. Their product uses the independent noises. -/
def row (r s : ℝ) (T X A B : Bool) :=
  p 0 X * p (r * σ X) A * p (s * σ T * σ X) B

/-- Given T, A is fair and the product AB carries the remaining evidence. -/
theorem row_law (r s : ℝ) (T A B : Bool) :
    ∑ X, row r s T X A B = (1 + r * s * σ T * σ A * σ B) / 4 := by
  simp [row, p]
  ring

theorem fair_given_T (r s : ℝ) (T A : Bool) :
    ∑ B, ∑ X, row r s T X A B = 1 / 2 := by
  simp_rw [row_law]
  simp [σ]
  ring

theorem product_mean (r s : ℝ) (T : Bool) :
    ∑ A, ∑ B, (∑ X, row r s T X A B) * (σ A * σ B) = r * s * σ T := by
  simp_rw [row_law]
  simp [σ]
  ring

structure Model where
  t : ℝ
  r : ℝ
  s : ℝ
  ht : |t| ≤ 1
  hr : r ∈ Set.Ico (0 : ℝ) 1
  hs : s ∈ Set.Ico (0 : ℝ) 1

namespace Model
variable (M : Model)

theorem joint_nonneg (T X A B : Bool) : 0 ≤ p M.t T * row M.r M.s T X A B := by
  have hr : |M.r * σ X| ≤ 1 := by simpa [abs_mul, abs_of_nonneg M.hr.1] using M.hr.2.le
  have hs : |M.s * σ T * σ X| ≤ 1 := by simpa [abs_mul, abs_of_nonneg M.hs.1] using M.hs.2.le
  exact mul_nonneg (p_nonneg M.ht T)
    (mul_nonneg (mul_nonneg (p_nonneg (by norm_num) X) (p_nonneg hr A)) (p_nonneg hs B))

/-- Unnormalized moment on the event with these observed A and B. -/
def moment (A B : Bool) (f : Bool → Bool → ℝ) :=
  ∑ T, ∑ X, p M.t T * row M.r M.s T X A B * f T X

def evidence (A B : Bool) := M.moment A B (fun _ _ => 1)
def hMass (A B : Bool) := M.moment A B (fun T X => σ T * σ X)
def m (A : Bool) := M.r * M.t * σ A

lemma evidence_eq (A B : Bool) : M.evidence A B = (1 + M.m A * M.s * σ B) / 4 := by
  simp [evidence, moment, row, p, m]
  ring

lemma hMass_eq (A B : Bool) : M.hMass A B = (M.m A + M.s * σ B) / 4 := by
  simp [hMass, moment, row, p, m]
  ring

theorem fair_A (A : Bool) : ∑ B, M.evidence A B = 1 / 2 := by
  simp_rw [evidence_eq]
  simp [σ]
  ring

theorem normalized : ∑ A, ∑ B, M.evidence A B = 1 := by
  simp_rw [fair_A]
  norm_num

theorem mean_after_A (A : Bool) :
    (∑ B, M.hMass A B) / (∑ B, M.evidence A B) = M.r * M.t * σ A := by
  rw [M.fair_A]
  simp_rw [hMass_eq]
  simp [m, σ]
  ring

lemma abs_m (A : Bool) : |M.m A| = M.r * |M.t| := by
  simp [m, abs_mul, abs_of_nonneg M.hr.1]

lemma denominator_pos (A B : Bool) : 0 < 1 + M.m A * M.s * σ B := by
  have hm : |M.m A| ≤ 1 := by
    rw [M.abs_m]
    exact (mul_le_of_le_one_right M.hr.1 M.ht).trans M.hr.2.le
  have h : |M.m A * M.s * σ B| < 1 := by
    rw [abs_mul, abs_mul, abs_sign, mul_one, abs_of_nonneg M.hs.1]
    exact (mul_le_of_le_one_left M.hs.1 hm).trans_lt M.hs.2
  linarith [(abs_lt.mp h).1]

/-- The shared sign is updated as if AB were one sign with reliability r s. -/
theorem posterior_T (A B : Bool) :
    M.moment A B (fun T _ => σ T) / M.evidence A B =
      (M.t + M.r * M.s * σ A * σ B) / (1 + M.t * (M.r * M.s * σ A * σ B)) := by
  have ht : M.moment A B (fun T _ => σ T) = (M.t + M.r * M.s * σ A * σ B) / 4 := by
    simp [moment, row, p]
    ring
  rw [ht, M.evidence_eq, show M.t * (M.r * M.s * σ A * σ B) = M.m A * M.s * σ B by unfold m; ring]
  field_simp [(M.denominator_pos A B).ne']

def post (A B : Bool) := M.hMass A B / M.evidence A B

theorem posterior_H (A B : Bool) :
    M.post A B = (M.m A + M.s * σ B) / (1 + M.m A * M.s * σ B) := by
  rw [post, M.hMass_eq, M.evidence_eq]
  field_simp [(M.denominator_pos A B).ne']

def probB (A B : Bool) := M.evidence A B / (∑ b, M.evidence A b)

lemma weighted_abs (A B : Bool) :
    M.probB A B * |M.post A B| = |M.m A + M.s * σ B| / 2 := by
  have hd := M.denominator_pos A B
  rw [probB, M.fair_A, M.evidence_eq, M.posterior_H, abs_div, abs_of_pos hd]
  field_simp
  norm_num

private lemma abs_pair (x y : ℝ) (hy : 0 ≤ y) : (|x + y| + |x - y|) / 2 = max |x| y := by
  simp only [abs_eq_max_neg, max_def]
  split_ifs <;> linarith

theorem mean_abs_posterior (A : Bool) :
    ∑ B, M.probB A B * |M.post A B| = max |M.m A| M.s := by
  simp_rw [weighted_abs]
  rw [Fintype.sum_bool, ← add_div]
  simpa [σ, sub_eq_add_neg] using abs_pair (M.m A) M.s M.hs.1

/-- Choose the better of the two sign commands at each B. A wrong sign costs two. -/
def loss (A : Bool) :=
  ∑ B, M.probB A B * min (1 - M.post A B) (1 + M.post A B)

private lemma best_sign (v : ℝ) : min (1 - v) (1 + v) = 1 - |v| := by
  rcases le_total 0 v with h | h
  · rw [min_eq_left (by linarith), abs_of_nonneg h]
  · rw [min_eq_right (by linarith), abs_of_nonpos h, sub_neg_eq_add]

def tie := max M.r M.s - max M.s (M.r * |M.t|)

theorem conditional_loss (A : Bool) : M.loss A = (1 - max M.r M.s) + M.tie := by
  have h : ∑ B, M.probB A B = 1 := by
    unfold probB
    rw [← sum_div, M.fair_A]
    norm_num
  simp only [loss, best_sign, mul_sub, mul_one, sum_sub_distrib, h,
    M.mean_abs_posterior, M.abs_m, tie]
  rw [max_comm (M.r * |M.t|) M.s]
  ring

theorem tie_bounds : 0 ≤ M.tie ∧ M.tie ≤ M.r * (1 - |M.t|) := by
  have h := mul_le_of_le_one_right M.hr.1 M.ht
  simp only [tie, max_def]
  split_ifs <;> constructor <;> linarith

theorem tie_zero (h : M.r ≤ M.s) : M.tie = 0 := by
  rw [tie, max_eq_right h, max_eq_left ((mul_le_of_le_one_right M.hr.1 M.ht).trans h), sub_self]

theorem tie_no_local (h : M.s = 0) : M.tie = M.r * (1 - |M.t|) := by
  rw [tie, h, max_eq_left M.hr.1, max_eq_right (mul_nonneg M.hr.1 (abs_nonneg _))]
  ring

end Model

example : Nonempty Model := ⟨⟨0, 0, 0, by norm_num, by norm_num, by norm_num⟩⟩

#print axioms fair_given_T
#print axioms product_mean
#print axioms Model.joint_nonneg
#print axioms Model.normalized
#print axioms Model.mean_after_A
#print axioms Model.posterior_T
#print axioms Model.posterior_H
#print axioms Model.mean_abs_posterior
#print axioms Model.conditional_loss
#print axioms Model.tie_bounds
#print axioms Model.tie_zero
#print axioms Model.tie_no_local

end
end TieTransfer
