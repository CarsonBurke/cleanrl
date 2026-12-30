import CellBits
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Tactic.FieldSimp

/-!
# Disclosing the move after the curvature has been compressed

Item 299. The payoff is xᵀAy with entries of A independent fair signs
divided by √p. Even a writer given every sign before choosing its message
has limited accuracy on a later uniformly chosen column. The loss is the
sum of squared coordinate errors, averaged over columns and sign tables.
-/

namespace LateCurvature
open Finset
noncomputable section

abbrev Vec (p : ℕ) := Fin p → ℝ
abbrev Cell (p : ℕ) := Fin p × Fin p
abbrev Table (p : ℕ) := Cell p → Bool
variable {p : ℕ} {W : Type*}

def entry (H : Table p) (i j : Fin p) : ℝ :=
  CellBits.sign (H (i, j)) / Real.sqrt p

def axis (j : Fin p) (D : ℝ) : Vec p := fun k => if k = j then D else 0

def slope (H : Table p) (y : Vec p) : Vec p := fun i => ∑ j, entry H i j * y j

def pay (H : Table p) (x y : Vec p) : ℝ := ∑ i, x i * slope H y i

/-- The old slope vanishes for every possible table. -/
theorem slope_zero (H : Table p) : slope H 0 = 0 := by
  funext i
  simp [slope]

theorem slope_add (H : Table p) (y v : Vec p) :
    slope H (y + v) = slope H y + slope H v := by
  funext i
  simp only [slope, Pi.add_apply, mul_add, sum_add_distrib]

/-- Exact change in payoff, including the mixed quadratic term. -/
theorem pay_add (H : Table p) (x y u v : Vec p) :
    pay H (x + u) (y + v) = pay H x y + pay H u y + pay H x v + pay H u v := by
  simp only [pay, slope_add, Pi.add_apply, add_mul, mul_add, sum_add_distrib]
  ring

/-- Varying one x coordinate reads precisely its slope. -/
theorem pay_axis (H : Table p) (i : Fin p) (t : ℝ) (y : Vec p) :
    pay H (axis i t) y = t * slope H y i := by
  simp [pay, axis, ite_mul]

theorem slope_axis (H : Table p) (i j : Fin p) (D : ℝ) :
    slope H (axis j D) i = D / Real.sqrt p * CellBits.sign (H (i, j)) := by
  simp [slope, axis, entry, mul_ite]
  ring

/-- One basis pair discloses one entry of the unknown matrix. -/
theorem pay_basis (H : Table p) (i j : Fin p) :
    pay H (axis i 1) (axis j 1) = entry H i j := by
  rw [pay_axis, slope_axis, one_mul]
  unfold entry
  ring

/-- Squared vector error, averaged over a fresh uniform column. -/
def columnLoss (H : Table p) (D : ℝ) (answer : Fin p → Vec p) : ℝ :=
  (∑ j, ∑ i, (slope H (axis j D) i - answer j i) ^ 2) / p

/-- The table is sampled once, then the reader receives the column index. -/
def risk (D : ℝ) (write : Table p → W) (read : W → Fin p → Vec p) : ℝ :=
  (∑ H, columnLoss H D (read (write H))) / Fintype.card (Table p)

def normalize (D : ℝ) (answer : Fin p → Vec p) (k : Cell p) : ℝ :=
  answer k.2 k.1 / (D / Real.sqrt p)

/-- The inequality also covers zero displacement, so the decoder is
unrestricted even when division by the scale cannot recover its answer. -/
theorem scaled_error (p : ℕ) (D : ℝ) (b : Bool) (v : ℝ) :
    D ^ 2 / p * (1 - CellBits.gain b (v / (D / Real.sqrt p))) ≤
      (D / Real.sqrt p * CellBits.sign b - v) ^ 2 := by
  have hs : (D / Real.sqrt p) ^ 2 = D ^ 2 / p := by
    rw [div_pow, Real.sq_sqrt (Nat.cast_nonneg _)]
  rw [CellBits.gain_eq, sub_sub_cancel, ← hs, ← mul_pow, mul_sub]
  by_cases he : D / Real.sqrt p = 0
  · rw [he]
    simp only [zero_mul, sub_zero, zero_sub, neg_sq, zero_pow (by decide : 2 ≠ 0)]
    exact sq_nonneg _
  · rw [mul_div_cancel₀ _ he]

theorem cell_card (p : ℕ) : (Fintype.card (Cell p) : ℝ) = (p : ℝ) ^ 2 := by
  simp [Cell, sq]

theorem column_loss_bound (hp : 0 < p) (H : Table p) (D : ℝ) (answer : Fin p → Vec p) :
    D ^ 2 * (1 - CellBits.total H (normalize D answer) / Fintype.card (Cell p)) ≤
      columnLoss H D answer := by
  have hp' : (p : ℝ) ≠ 0 := by positivity
  calc
    _ = (∑ k : Cell p, D ^ 2 / (p : ℝ) *
          (1 - CellBits.gain (H k) (normalize D answer k))) / (p : ℝ) := by
      rw [← mul_sum, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one, cell_card]
      unfold CellBits.total
      field_simp
    _ ≤ (∑ k : Cell p, (D / Real.sqrt p * CellBits.sign (H k) - answer k.2 k.1) ^ 2) /
        (p : ℝ) :=
      div_le_div_of_nonneg_right (sum_le_sum fun k _ =>
        scaled_error p D (H k) (answer k.2 k.1)) (by positivity)
    _ = columnLoss H D answer := by
      rw [Fintype.sum_prod_type, sum_comm]
      simp only [columnLoss, slope_axis]

/-- No restriction on how the memory is filled or the vector is decoded.
The message is fixed before revealing the independent uniform column. -/
theorem late_column (hp : 0 < p) (D : ℝ) (R : ℕ) (messages : Finset W)
    (hR : messages.card ≤ 2 ^ R) (write : Table p → W)
    (hw : ∀ H, write H ∈ messages) (read : W → Fin p → Vec p) :
    D ^ 2 * (1 - 2 * R * Real.log 2 / (p : ℝ) ^ 2) ≤ risk D write read := by
  have : Nonempty (Fin p) := ⟨⟨0, hp⟩⟩
  let gain (H : Table p) :=
    CellBits.total H (normalize D (read (write H))) / Fintype.card (Cell p)
  have hgain : (∑ H, gain H) / Fintype.card (Table p) ≤
      2 * R * Real.log 2 / (p : ℝ) ^ 2 := by
    rw [← cell_card]
    exact CellBits.uniform_cell R messages hR write hw (fun w => normalize D (read w))
  have hn : (Fintype.card (Table p) : ℝ) ≠ 0 := by positivity
  calc
    _ ≤ D ^ 2 * (1 - (∑ H, gain H) / Fintype.card (Table p)) :=
      mul_le_mul_of_nonneg_left (sub_le_sub_left hgain 1) (sq_nonneg _)
    _ = (∑ H, D ^ 2 * (1 - gain H)) / Fintype.card (Table p) := by
      rw [← mul_sum, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one]
      field_simp
    _ ≤ risk D write read := div_le_div_of_nonneg_right
      (sum_le_sum fun H _ => column_loss_bound hp H D (read (write H))) (by positivity)

/-- Private randomness at write time can produce any conditional law of the
message given the table. The subsequent column remains independent. -/
theorem randomized_late_column (hp : 0 < p) (D : ℝ) (R : ℕ) (messages : Finset W)
    (hR : messages.card ≤ 2 ^ R) (law : Table p → W → ℝ)
    (hpos : ∀ H, ∀ w ∈ messages, 0 ≤ law H w)
    (hmass : ∀ H, ∑ w ∈ messages, law H w = 1) (read : W → Fin p → Vec p) :
    D ^ 2 * (1 - 2 * R * Real.log 2 / (p : ℝ) ^ 2) ≤
      (∑ H, ∑ w ∈ messages, law H w * columnLoss H D (read w)) /
        Fintype.card (Table p) := by
  have hn : messages.Nonempty := by
    by_contra! he
    simpa [he] using hmass (fun _ => false)
  obtain ⟨write, hw⟩ := Classical.axiomOfChoice
    (fun H : Table p => messages.exists_min_image (fun w => columnLoss H D (read w)) hn)
  refine (late_column hp D R messages hR write (fun H => (hw H).1) read).trans ?_
  refine div_le_div_of_nonneg_right (sum_le_sum fun H _ => ?_) (by positivity)
  calc
    _ = ∑ w ∈ messages, law H w * columnLoss H D (read (write H)) := by
      rw [← sum_mul, hmass, one_mul]
    _ ≤ _ := sum_le_sum fun w hw' =>
      mul_le_mul_of_nonneg_left ((hw H).2 w hw') (hpos H w hw')

private theorem column_eq {H G : Table p} {D : ℝ} (hD : D ≠ 0) (j : Fin p)
    (he : slope H (axis j D) = slope G (axis j D)) (i : Fin p) :
    H (i, j) = G (i, j) := by
  have hp : 0 < p := Nat.zero_lt_of_lt j.isLt
  have hs : D / Real.sqrt p ≠ 0 := div_ne_zero hD (by positivity)
  have h := congrFun he i
  rw [slope_axis, slope_axis] at h
  have hinj : Function.Injective CellBits.sign := by
    intro b c hbc
    cases b <;> cases c <;> first | rfl | norm_num [CellBits.sign] at hbc
  exact hinj (mul_left_cancel₀ hs h)

/-- An exact answer to every possible late move distinguishes all sign tables. -/
theorem exact_late_size {D : ℝ} (hD : D ≠ 0) (messages : Finset W)
    (write : Table p → W) (hw : ∀ H, write H ∈ messages) (read : W → Fin p → Vec p)
    (hex : ∀ H j, read (write H) j = slope H (axis j D)) :
    2 ^ (p ^ 2) ≤ messages.card := by
  have hinj : Function.Injective write := by
    intro H G he
    funext k
    exact column_eq (H := H) (G := G) hD k.2 (by rw [← hex, ← hex, he]) k.1
  have hc : (univ : Finset (Table p)).card ≤ messages.card :=
    card_le_card_of_injOn write (fun H _ => hw H) hinj.injOn
  simpa [Table, Cell, sq] using hc

/-- Even when the column is known, exact recovery needs all p signs. -/
theorem exact_early_size {D : ℝ} (hD : D ≠ 0) (j : Fin p) (messages : Finset W)
    (write : Table p → W) (hw : ∀ H, write H ∈ messages) (read : W → Vec p)
    (hex : ∀ H, read (write H) = slope H (axis j D)) :
    2 ^ p ≤ messages.card := by
  let repeatColumn (b : Fin p → Bool) : Table p := fun k => b k.1
  have hinj : Function.Injective (fun b => write (repeatColumn b)) := by
    intro b c he
    change write (repeatColumn b) = write (repeatColumn c) at he
    funext i
    exact column_eq (H := repeatColumn b) (G := repeatColumn c) hD j
      (by rw [← hex, ← hex, he]) i
  have hc : (univ : Finset (Fin p → Bool)).card ≤ messages.card :=
    card_le_card_of_injOn _ (fun b _ => hw (repeatColumn b)) hinj.injOn
  simpa using hc

/-- If the column is already known at write time, p bits suffice. -/
theorem early_column (D : ℝ) (j : Fin p) :
    Fintype.card (Fin p → Bool) = 2 ^ p ∧
    ∃ (write : Table p → (Fin p → Bool)) (read : (Fin p → Bool) → Vec p),
      ∀ H, read (write H) = slope H (axis j D) := by
  refine ⟨by simp, fun H i => H (i, j),
    fun b i => D / Real.sqrt p * CellBits.sign (b i), ?_⟩
  intro H
  funext i
  exact (slope_axis H i j D).symm

#print axioms pay_add
#print axioms pay_basis
#print axioms slope_zero
#print axioms slope_axis
#print axioms late_column
#print axioms randomized_late_column
#print axioms exact_late_size
#print axioms exact_early_size
#print axioms early_column

end
end LateCurvature
