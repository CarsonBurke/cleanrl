import SmallMemoryPay

/-! The two cells distinguish the two unanimous strings. Each
then has common mass A and independent mass at least x. -/
namespace OneBitKind
open Finset

theorem isolate (A x u v : ℝ) (hu : x ≤ u) (hv : x ≤ v) :
    max (A-u) 0 + max (A-v) 0 ≤
    max (A-x) 0 + max (A-(u+v-x)) 0 := by
  have h := le_max_left (A-x) 0
  have k := le_max_left (A-(u+v-x)) 0
  have h' := le_max_right (A-x) 0
  have k' := le_max_right (A-(u+v-x)) 0
  rcases le_total (A-u) 0 with h1 | h1 <;>
    rcases le_total (A-v) 0 with h2 | h2
  · rw [max_eq_right h1, max_eq_right h2]
    linarith
  · rw [max_eq_right h1, max_eq_left h2]
    linarith
  · rw [max_eq_left h1, max_eq_right h2]
    linarith
  · rw [max_eq_left h1, max_eq_left h2]
    linarith

/-- At q = 1/2 after k = i+1 observations, the independent mass
of one string is (1/2)^i / 4. Sum the excess over n further asks. -/
theorem half (n : ℕ) :
    (∑ i ∈ range n, (1 - (1/2:ℝ)^i)/16) =
      (n - 2 + 2*(1/2:ℝ)^n)/16 := by
  induction n with
  | zero => norm_num
  | succ n ih =>
    rw [sum_range_succ, ih, Nat.cast_succ, pow_succ]
    ring

end OneBitKind
#print axioms OneBitKind.isolate
#print axioms OneBitKind.half
