import Mathlib.Tactic

/-!
# Exact policy tilts on finite command sets

Histories may include the program's memory. The comparison sums over
successive whole programs from a common start. The cumulative theorem
takes the performance difference identity and the continuation value
improvement as premises. The comparator may put zero mass on any act.
-/

namespace PolicyTilt
noncomputable section
open Finset

structure Law (A : Type*) [Fintype A] where
  prob : A → ℝ
  nn : ∀ a, 0 ≤ prob a
  mass : ∑ a, prob a = 1

variable {A : Type*} [Fintype A]

/-- The prefactor gives zero contribution where the comparator vanishes. -/
def KL (b p : Law A) : ℝ :=
  ∑ a, b.prob a * (Real.log (b.prob a) - Real.log (p.prob a))

def gap (b p : Law A) (Q : A → ℝ) : ℝ :=
  ∑ a, (b.prob a - p.prob a) * Q a

def Tilt (p q : Law A) (Q : A → ℝ) (η : ℝ) : Prop :=
  ∃ c : ℝ, ∀ a, Real.log (q.prob a / p.prob a) = η * Q a - c

theorem kl_nonneg (b p : Law A) (hp : ∀ a, 0 < p.prob a) : 0 ≤ KL b p := by
  have zero : (∑ a, (b.prob a - p.prob a)) = 0 := by
    rw [sum_sub_distrib, b.mass, p.mass, sub_self]
  rw [← zero]
  refine sum_le_sum fun a _ => ?_
  rcases (b.nn a).eq_or_lt with hb | hb
  · rw [← hb, zero_mul, zero_sub]
    exact neg_nonpos.mpr (hp a).le
  have h := Real.log_le_sub_one_of_pos (div_pos (hp a) hb)
  rw [Real.log_div (hp a).ne' hb.ne'] at h
  have k := mul_le_mul_of_nonneg_left h hb.le
  rw [mul_sub (b.prob a) (_ / _), mul_div_cancel₀ _ hb.ne', mul_one] at k
  linarith

variable {p q : Law A} {Q : A → ℝ} {η : ℝ}

theorem tilt_eq (b : Law A) (hp : ∀ a, 0 < p.prob a) (hq : ∀ a, 0 < q.prob a)
    (tilt : Tilt p q Q η) :
    η * gap b p Q = KL b p - KL b q + KL p q := by
  obtain ⟨c, hc⟩ := tilt
  calc
    _ = η * gap b p Q - (∑ a, (b.prob a - p.prob a)) * c := by
      rw [sum_sub_distrib, b.mass, p.mass, sub_self, zero_mul, sub_zero]
    _ = _ := by
      unfold gap KL
      rw [mul_sum, sum_mul, ← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib]
      refine sum_congr rfl fun a _ => ?_
      have h := hc a
      rw [Real.log_div (hq a).ne' (hp a).ne'] at h
      linear_combination (p.prob a - b.prob a) * h

/-- Changing the next command alone earns both directions of KL.
The premise allows the improved continuation to earn still more. -/
theorem step_bound (b : Law A) (hp : ∀ a, 0 < p.prob a) (hq : ∀ a, 0 < q.prob a)
    (tilt : Tilt p q Q η) (hη : 0 < η) {v : ℝ} (improve : gap q p Q ≤ v) :
    η * gap b p Q ≤ KL b p - KL b q + η * v := by
  have self := tilt_eq q hp hq tilt
  have zero : KL q q = 0 := by simp [KL]
  rw [tilt_eq b hp hq tilt]
  linarith only [self, zero, kl_nonneg q p hp, mul_le_mul_of_nonneg_left improve hη.le]

/-- d is the fixed comparator's expected visit count at each history.
Q n uses the old continuation, V n is its value, and J n its start value. -/
theorem cumulative {H : Type*} [Fintype H] (M : ℕ) (d : H → ℝ) (b : H → Law A)
    (π : ℕ → H → Law A) (worth : ℕ → H → A → ℝ) (V : ℕ → H → ℝ)
    (Jb : ℝ) (J : ℕ → ℝ) (hη : 0 < η) (hd : ∀ h, 0 ≤ d h)
    (pos : ∀ n ≤ M, ∀ h a, 0 < (π n h).prob a)
    (tilt : ∀ n < M, ∀ h, Tilt (π n h) (π (n+1) h) (worth n h) η)
    (performance : ∀ n < M, Jb - J n = ∑ h, d h * gap (b h) (π n h) (worth n h))
    (improve : ∀ n < M, ∀ h,
      gap (π (n+1) h) (π n h) (worth n h) ≤ V (n+1) h - V n h) :
    η * (∑ n ∈ range M, (Jb - J n)) ≤
      (∑ h, d h * KL (b h) (π 0 h)) + η * ∑ h, d h * (V M h - V 0 h) := by
  let Φ (n : ℕ) := ∑ h, d h * (KL (b h) (π n h) - η * V n h)
  calc
    _ = ∑ n ∈ range M, η * (Jb - J n) := mul_sum ..
    _ ≤ ∑ n ∈ range M, (Φ n - Φ (n+1)) := by
      refine sum_le_sum fun n hn => ?_
      have lt := mem_range.mp hn
      unfold Φ
      rw [performance n lt, mul_sum, ← sum_sub_distrib]
      refine sum_le_sum fun h _ => ?_
      have row := step_bound (b h) (pos n lt.le h) (pos (n+1) lt h)
        (tilt n lt h) hη (improve n lt h)
      linarith only [mul_le_mul_of_nonneg_left row (hd h)]
    _ = Φ 0 - Φ M := sum_range_sub' Φ M
    _ ≤ _ := by
      unfold Φ
      rw [← sum_sub_distrib, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun h _ => ?_
      linarith only [mul_nonneg (hd h) (kl_nonneg (b h) _ (pos M le_rfl h))]

end
end PolicyTilt

#print axioms PolicyTilt.kl_nonneg
#print axioms PolicyTilt.tilt_eq
#print axioms PolicyTilt.step_bound
#print axioms PolicyTilt.cumulative
