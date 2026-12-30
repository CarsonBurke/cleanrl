import SmallMemoryPay
import Mathlib.Data.Fintype.Pi

/-! Finite contributions of a refit, irreversible merging and a
balanced value transfer on the actual visit. -/
namespace MergeBooking
open Finset
noncomputable section
variable {I : Type*} [Fintype I]

theorem spare (mass part old best : ℝ) (hm : 0 < mass) (hp : 0 < part)
    (gain : old < best) :
    mass*old < mass*((1-part)*old+part*best) := by
  linarith only [mul_pos (mul_pos hm hp) (sub_pos.mpr gain)]

theorem count (N P K b : ℕ) (pure : b+2 ≤ P)
    (cells : b ≤ K) (sources : b + 2*(K-b) ≤ N) :
    2*K+2 ≤ N+P := by omega

section Width
variable [DecidableEq I]

def coefficient (s : Bool) (j q : I) : ℝ :=
  if s then (if j = q then 3 else 1) else (if j = q then -1 else -3)

def response (z q : I) : ℝ := if z = q then 1 else -1

omit [Fintype I] in
theorem reader (j q : I) :
    (coefficient true j q + coefficient false j q)/2 = response j q := by
  by_cases h : j = q <;> norm_num [coefficient, response, h]

theorem writer (s : Bool) (j z : I) (neq : j ≠ z) :
    ∑ q : I, coefficient s j q * (response j q - response z q) = 4 := by
  have eq (q : I) : coefficient s j q * (response j q - response z q) =
      (if j = q then 2 * coefficient s j j else 0) -
      (if z = q then 2 * coefficient s j z else 0) := by
    by_cases h : j = q
    · subst q
      simp [response, Ne.symm neq]
      ring
    by_cases k : z = q
    · subst q
      simp [response, neq]
      ring
    simp [response, h, k]
  simp_rw [eq, sum_sub_distrib]
  cases s <;> norm_num [coefficient, neq]

omit [Fintype I] in
theorem gap (j q : I) :
    (coefficient true j q - coefficient false j q)/2 -
    (coefficient true j q + coefficient false j q)/2 * response j q = 1 := by
  by_cases h : j = q <;> norm_num [coefficient, response, h]

end Width

theorem telescope (r B : ℕ → ℝ) (n : ℕ) :
    (∑ t ∈ range n, (r t + B (t+1) - B t)) =
    (∑ t ∈ range n, r t) + B n - B 0 := by
  simp_rw [add_sub_assoc, sum_add_distrib, sum_range_sub]

theorem exact_book (r next now v u a b : ℝ) (arrive : a = v-next)
    (depart : b = u-now) :
    (r+a-b)+next-now = r+v-u := by rw [arrive, depart]; ring

/-- Fine and retained optima on the same conditional group.
The latter response is fixed throughout this group. -/
theorem split (w best selected given : I → ℝ)
    (bb : ℝ) (avg : bb = ∑ i, w i*selected i)
    (top : ∀ i, selected i ≤ best i) (pos : ∀ i, 0 ≤ w i) :
    0 ≤ (∑ i, w i*best i)-bb ∧
    (∑ i, w i*(best i-given i)) =
        ((∑ i, w i*best i)-bb) + (bb-(∑ i, w i*given i)) := by
  constructor
  · rw [avg]
    exact sub_nonneg.mpr (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (top i) (pos i))
  · simp only [mul_sub, sum_sub_distrib]
    ring

theorem comparison (opt chosen eOpt eChosen bOpt bChosen : ℝ)
    (wins : opt+eOpt+bOpt ≤ chosen+eChosen+bChosen) :
    opt-chosen ≤ eChosen+bChosen-(eOpt+bOpt) := by linarith

theorem retroactive (p old now : I → ℝ) :
    (∑ i, p i * old i) + (∑ i, p i * (now i-old i)) =
      ∑ i, p i * now i := by
  simp only [mul_sub, sum_sub_distrib]
  ring

/-- Every final question can distinguish the corresponding bit. -/
theorem access [DecidableEq I] {M : Type*} [Fintype M] (write : (I → Bool) → M)
    (read : M → I → Bool) (ok : ∀ x j, read (write x) j = x j) :
    Fintype.card (I → Bool) ≤ Fintype.card M := by
  apply Fintype.card_le_of_injective write
  intro x y eq
  funext i
  calc
    x i = read (write x) i := (ok x i).symm
    _ = read (write y) i := by rw [eq]
    _ = y i := ok y i

end
end MergeBooking
