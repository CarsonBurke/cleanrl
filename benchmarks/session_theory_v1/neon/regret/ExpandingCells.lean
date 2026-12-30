import Mathlib.Tactic

/-!
# What an expanding deterministic body reveals

An issued signed command a puts a H / g^k into an observed coordinate.
The body subsequently multiplies the coordinate by g at each of k turns.
Everything is exact, including the record of a. Distinct cells can carry
independent signs, or copies of one bit with known signs. The equations
of motion are identical in those two cases.

The uniform query is drawn from all cells, including those already seen.
The independent case uses the conditional product law on unvisited cells.
The results on repeated starts count starting rows, not physical turns.
-/

namespace ExpandingCells
open Finset
noncomputable section

def sign (a : Bool) : ℝ := if a then 1 else -1

@[simp] theorem sign_sq (a : Bool) : sign a ^ 2 = 1 := by
  cases a <;> norm_num [sign]

def stretch (g : ℝ) : ℕ → ℝ → ℝ
  | 0, y => y
  | k+1, y => g * stretch g k y

theorem stretch_eq (g : ℝ) (k : ℕ) (y : ℝ) :
    stretch g k y = g ^ k * y := by
  induction k with
  | zero => simp [stretch]
  | succ k ih => rw [stretch, ih, pow_succ]; ring

def inject (g : ℝ) (k : ℕ) (a : Bool) (H : ℝ) := sign a * H / g ^ k

theorem exact_pay {g : ℝ} (hg : g ≠ 0) (k : ℕ) (a : Bool) (H : ℝ) :
    stretch g k (inject g k a H) = sign a * H := by
  rw [stretch_eq, inject, mul_div_cancel₀ _ (pow_ne_zero k hg)]

/-- The first row alone reveals the local effect. -/
theorem first_row {g : ℝ} (hg : g ≠ 0) (k : ℕ) (a : Bool) (H : ℝ) :
    sign a * (g ^ k * inject g k a H) = H := by
  rw [← stretch_eq, exact_pay hg, ← mul_assoc, ← sq, sign_sq, one_mul]

/-- With a common unknown sign B and known pattern s, one cell i
determines the effect at every j, whatever the reach. -/
theorem one_row {ι : Type*} {g : ℝ} (hg : g ≠ 0) (k : ℕ) (a : Bool)
    (s : ι → Bool) (B : ℝ) (i j : ι) :
    sign (s j) * (sign (s i) *
      (sign a * (g ^ k * inject g k a (B * sign (s i))))) = B * sign (s j) := by
  rw [first_row hg, mul_left_comm (sign (s i)) B, ← sq, sign_sq, mul_one, mul_comm]

/-- The mean of a supplied command is t in [-1,1]. Its payoff has
slope H at every t, without differentiating through the path. -/
theorem mean_pay {g : ℝ} (hg : g ≠ 0) (k : ℕ) (H t : ℝ) :
    (1+t)/2 * stretch g k (inject g k true H) +
    (1-t)/2 * stretch g k (inject g k false H) = t * H := by
  rw [exact_pay hg, exact_pay hg]
  norm_num [sign]
  ring

/-- The conditional expected score 2 v H - v², summed over all cells.
Seen signs h are known. An unread sign has conditional mean zero.
The final two sums are precisely the excess risk of a given reader. -/
theorem independent_score {m u : ℕ} (h : Fin m → Bool)
    (known : Fin m → ℝ) (fresh : Fin u → ℝ) :
    (∑ i, (2 * known i * sign (h i) - known i ^ 2)) +
    (∑ i, ((2 * fresh i - fresh i ^ 2)/2 + (-2 * fresh i - fresh i ^ 2)/2)) =
      (m : ℝ) - (∑ i, (known i - sign (h i)) ^ 2) - ∑ i, fresh i ^ 2 := by
  have hs (i : Fin m) : 2 * known i * sign (h i) - known i ^ 2 =
      1 - (known i - sign (h i)) ^ 2 := by nlinarith [sign_sq (h i)]
  have hu (x : ℝ) : (2*x-x^2)/2 + (-2*x-x^2)/2 = -(x^2) := by ring
  simp only [hs, hu, sum_sub_distrib, sum_neg_distrib, sum_const, card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one]
  ring

theorem attained_share {m u : ℕ} (h : Fin m → Bool) :
    ((∑ i, (2 * sign (h i) * sign (h i) - sign (h i) ^ 2)) +
    (∑ _i : Fin u, ((2 * (0 : ℝ) - 0 ^ 2)/2 + (-2 * 0 - 0 ^ 2)/2))) /
      ((m : ℝ) + u) = m / ((m : ℝ) + u) := by
  rw [independent_score h (fun i => sign (h i)) (fun _ : Fin u => 0)]
  simp

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Probability of missing one specified cell in n independent starts. -/
theorem missed (i : ι) (n : ℕ) :
    (∑ x : Fin n → ι, ∏ t, (if x t = i then 0 else
      (1 / Fintype.card ι : ℝ))) = (1 - 1 / (Fintype.card ι : ℝ)) ^ n := by
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by
    let _ : Nonempty ι := ⟨i⟩
    exact_mod_cast Fintype.card_ne_zero
  have hf (j : ι) : (if j = i then 0 else (1 / Fintype.card ι : ℝ)) =
      1 / (Fintype.card ι : ℝ) - if j = i then 1 / (Fintype.card ι : ℝ) else 0 := by
    split <;> ring
  rw [← Fintype.prod_sum (κ := fun _ : Fin n => ι)
    (fun _ j => if j = i then 0 else (1 / Fintype.card ι : ℝ))]
  simp only [hf, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, sum_ite_eq',
    mem_univ, ite_true, mul_one_div, div_self hn, prod_const, Fintype.card_fin]

/-- For M=g^(dk) substitute that cardinality on the right. Each summand
is the indicator of having seen i times the uniform path probability. -/
theorem expected_share [Nonempty ι] (n : ℕ) :
    (∑ i : ι, ∑ x : Fin n → ι, ((∏ _t : Fin n, (1 / Fintype.card ι : ℝ)) -
      ∏ t, (if x t = i then 0 else (1 / Fintype.card ι : ℝ)))) /
      Fintype.card ι = 1 - (1 - 1 / (Fintype.card ι : ℝ)) ^ n := by
  have hn : (Fintype.card ι : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have ho : (∑ _x : Fin n → ι, (∏ _t : Fin n, (1 / Fintype.card ι : ℝ))) = 1 := by
    rw [← Fintype.prod_sum (κ := fun _ : Fin n => ι)
      (fun _ _ => (1 / Fintype.card ι : ℝ))]
    simp [hn]
  simp_rw [sum_sub_distrib, ho, missed]
  simp only [sum_const, card_univ, nsmul_eq_mul]
  rw [← mul_sub, mul_div_cancel_left₀ _ hn]

end
end ExpandingCells

#print axioms ExpandingCells.stretch_eq
#print axioms ExpandingCells.exact_pay
#print axioms ExpandingCells.first_row
#print axioms ExpandingCells.one_row
#print axioms ExpandingCells.mean_pay
#print axioms ExpandingCells.independent_score
#print axioms ExpandingCells.attained_share
#print axioms ExpandingCells.missed
#print axioms ExpandingCells.expected_share
