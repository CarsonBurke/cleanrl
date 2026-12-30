import ExpandingCells
import PatternUpper
import RetainedEvidence

/-!
# One shared unknown for many local signs

The m observed cells and u as yet unobserved cells are disjoint.
Conditional on a fair common sign, all cell signs are independent with
mean either ρ or -ρ. A cell is fixed once drawn. There is no fresh
outcome noise on a repeated visit. All formulas are finite sums.

The uniform shift of the supplied program has slope equal to the mean
of the cell signs by ExpandingCells.mean_pay. Predicting that mean can
require much less memory than predicting the individual signs.
-/

namespace SharedSlope
open Finset Real AdaptiveTie PatternFloor PatternUpper
open ExpandingCells (sign sign_sq)
noncomputable section

abbrev Tape (n : ℕ) := Fin n → Bool

/-- Uncertainty for any weighted sum under a single independent law.
The offset allows a known part and an arbitrary forecast. -/
theorem private_square (p : Bool → ℝ) (hp : p true + p false = 1)
    {n : ℕ} (v : Fin n → ℝ) (a : ℝ) :
    (∑ x : Tape n, (∏ i, p (x i)) * (a + ∑ i, v i * sign (x i)) ^ 2) =
      (a + (p true - p false) * ∑ i, v i)^2 +
        (1 - (p true - p false)^2) * ∑ i, v i ^ 2 := by
  induction n generalizing a with
  | zero => simp
  | succ n ih =>
    let u : Fin n → ℝ := fun i => v i.succ
    have split :
        (∑ x : Tape (n+1), (∏ i, p (x i)) * (a + ∑ i, v i * sign (x i)) ^ 2) =
          ∑ b : Bool, p b * ∑ x : Tape n, (∏ i, p (x i)) *
            (a + v 0 * sign b + ∑ i, u i * sign (x i)) ^ 2 := by
      rw [← Equiv.sum_comp (Fin.consEquiv (fun _ : Fin (n+1) => Bool)), Fintype.sum_prod_type]
      refine sum_congr rfl fun b _ => ?_
      rw [mul_sum]
      refine sum_congr rfl fun x _ => ?_
      simp [Fin.prod_univ_succ, Fin.sum_univ_succ, u, add_assoc, mul_assoc]
    rw [split, Fintype.sum_bool, ih, ih, Fin.sum_univ_succ v,
      Fin.sum_univ_succ (fun i => v i ^ 2)]
    simp only [u, sign, Bool.false_eq_true, ↓reduceIte]
    rw [show p false = 1 - p true by linarith]
    ring

/-- A coarse observation that reveals only a bin of n fair signs,
even with their entire table in hand. Its best expected gain is 1/n. -/
theorem bin_gain {n : ℕ} (hn : 0 < n) :
    (∑ x : Tape n, (∏ _i : Fin n, (1/2 : ℝ)) *
      ((0:ℝ) + ∑ i, (1 / (n:ℝ)) * sign (x i))^2) = 1 / (n:ℝ) := by
  rw [private_square (fun _ => 1/2) (by norm_num) (fun _ : Fin n => 1 / (n:ℝ)) 0]
  simp
  field_simp

variable {ρ : ℝ} {m u : ℕ}

def evidence (m : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) : Row (Tape m) where
  p := law ρ (fun _ => false)
  q := law ρ (fun _ => true)
  hp x := (law_pos h h' _ x).le
  hq x := (law_pos h h' _ x).le
  sumP := law_total _ _
  sumQ := law_total _ _

def bias (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) :=
  2 * (evidence m h h').post (1/2) x - 1

def doubt (m : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :=
  ∑ x, (evidence m h h').mass (1/2) x * (1 - bias h h' x ^ 2)

theorem tape_affinity (m : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :
    (evidence m h h').aff = (√(1-ρ^2)) ^ m := by
  have hd : disagreements (fun _ : Fin m => false) (fun _ => true) = m := by
    simp [disagreements]
  rcases h.eq_or_lt with h0 | hp
  · subst ρ
    have he : law 0 (fun _ : Fin m => false) = law 0 (fun _ => true) := by
      funext x
      simp [law, cell]
    have hn (x : Tape m) : 0 ≤ law 0 (fun _ => true) x := (law_pos h h' _ x).le
    simp only [Row.aff, evidence, he, ← sq, sq_sqrt (hn _), law_total]
    norm_num
  have he := affinity hp h' (fun _ : Fin m => false) (fun _ => true)
  rw [hd] at he
  rw [← he, Row.aff]
  exact sum_congr rfl fun x _ => (sqrt_mul ((evidence m h h').hp x) _).symm

theorem uncertainty (m : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :
    (1-ρ^2)^m ≤ doubt m h h' ∧ doubt m h h' ≤ (√(1-ρ^2)) ^ m := by
  have hd : doubt m h h' = 4 * (evidence m h h').risk (1/2) := by
    rw [doubt, Row.risk, mul_sum]
    exact sum_congr rfl fun _ _ => by unfold bias; ring
  have ha : amp (1/2) = 1/2 := by
    rw [amp, show (1:ℝ)/2 * (1-1/2) = (1/2)^2 by norm_num, sqrt_sq (by norm_num)]
  have hn : 0 ≤ 1-ρ^2 := by nlinarith
  have hs : ((√(1-ρ^2))^m)^2 = (1-ρ^2)^m := by
    rw [← pow_mul, mul_comm m, pow_mul, sq_sqrt hn]
  obtain ⟨hl, hu⟩ := (evidence m h h').risk_bounds (p := 1/2) (by constructor <;> norm_num)
  rw [tape_affinity, ha, mul_pow, hs] at hl
  rw [tape_affinity, ha] at hu
  rw [hd]
  constructor <;> linarith

/-- Given one observed tape, the unseen signs have a two-component
product mixture. This is the exact squared loss of a weighted sum,
including its offset a, under that conditional law. -/
def conditional (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (v : Fin u → ℝ) (a : ℝ) :=
  ∑ y : Tape u, (evidence u h h').mass ((evidence m h h').post (1/2) x) y *
    (a + ∑ i, v i * sign (y i))^2

theorem conditional_mass (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (y : Tape u) :
    (evidence m h h').mass (1/2) x *
      (evidence u h h').mass ((evidence m h h').post (1/2) x) y =
    (law ρ (fun _ => false) x * law ρ (fun _ => false) y +
      law ρ (fun _ => true) x * law ρ (fun _ => true) y) / 2 := by
  let r := evidence m h h'
  let s := evidence u h h'
  change r.mass (1/2) x * ((1-r.post (1/2) x)*s.p y + r.post (1/2) x*s.q y) =
    (r.p x*s.p y + r.q x*s.q y) / 2
  rw [mul_add, ← mul_assoc, ← mul_assoc, mul_sub, mul_one,
    r.posterior_mass (w := 1/2) (by constructor <;> norm_num)]
  unfold Row.mass
  ring

/-- The private uncertainty is proportional to the sum of squared
weights. The common uncertainty sees the square of their sum. -/
theorem conditional_loss (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (v : Fin u → ℝ) (a : ℝ) :
    conditional h h' x v a =
      (a + ρ * bias h h' x * ∑ i, v i)^2 +
      (1 - ρ^2) * (∑ i, v i^2) + (ρ * ∑ i, v i)^2 * (1 - bias h h' x ^ 2) := by
  have hp (b : Bool) : cell ρ b true + cell ρ b false = 1 := by
    rw [← Fintype.sum_bool]
    exact cell_total ρ b
  have hn : cell ρ false true - cell ρ false false = -ρ := by simp [cell]; ring
  have hy : cell ρ true true - cell ρ true false = ρ := by simp [cell]; ring
  let w := (evidence m h h').post (1/2) x
  change (∑ y : Tape u, ((1-w) * (∏ i, cell ρ false (y i)) +
    w * (∏ i, cell ρ true (y i))) * (a + ∑ i, v i * sign (y i))^2) = _
  simp only [add_mul, mul_assoc, sum_add_distrib, ← mul_sum]
  rw [private_square _ (hp false), private_square _ (hp true), hn, hy]
  change _ = (a + ρ * ((2*w-1) * ∑ i, v i))^2 +
    (1 - ρ^2) * (∑ i, v i^2) + (ρ * ∑ i, v i)^2 * (1 - (2*w-1)^2)
  ring

def seen (x : Tape m) := ∑ i, sign (x i)

def predict (u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) :=
  (seen x + u * ρ * bias h h' x) / (m + u : ℝ)

def cost (u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (y : ℝ) :=
  conditional h h' x (fun _ : Fin u => 1 / (m + u : ℝ)) (seen x / (m + u : ℝ) - y)

theorem mean_loss (u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (y : ℝ) :
    cost u h h' x y = (predict u h h' x - y)^2 +
      u * (1-ρ^2) / (m + u : ℝ)^2 +
      (u * ρ / (m+u : ℝ))^2 * (1 - bias h h' x ^ 2) := by
  rw [cost, conditional_loss, predict]
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, div_eq_mul_inv, ← inv_pow]
  ring

theorem optimal (u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (y : ℝ) :
    cost u h h' x (predict u h h' x) ≤ cost u h h' x y := by
  rw [mean_loss, mean_loss, sub_self]
  simpa using sq_nonneg (predict u h h' x - y)

def risk (m u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :=
  ∑ x, (evidence m h h').mass (1/2) x * cost u h h' x (predict u h h' x)

theorem summed (m u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :
    risk m u h h' = u * (1-ρ^2) / (m+u : ℝ)^2 + (u * ρ / (m+u : ℝ))^2 * doubt m h h' := by
  unfold risk
  simp_rw [mean_loss, sub_self, zero_pow (by decide : 2 ≠ 0), zero_add, mul_add]
  rw [sum_add_distrib, ← sum_mul, Row.mass_sum, one_mul, doubt, mul_sum]
  congr 1
  exact sum_congr rfl fun _ _ => by ring


/-- Only the count is needed when the age is given. -/
def count (x : Tape m) : Fin (m+1) :=
  ⟨#{i | x i = true}, by
    have hu := card_filter_le (univ : Finset (Fin m)) (fun i => x i = true)
    simpa using Nat.lt_succ_of_le hu⟩

theorem seen_count (x : Tape m) : seen x = 2 * ((count x).val : ℝ) - m := by
  have he (i : Fin m) : sign (x i) = 2 * (if x i = true then 1 else (0:ℝ)) - 1 := by
    cases x i <;> norm_num [sign]
  unfold seen
  simp_rw [he]
  rw [sum_sub_distrib, ← mul_sum, sum_boole]
  simp [count]

def like (ρ : ℝ) (b : Bool) (k : Fin (m+1)) :=
  (cell ρ b true)^k.val * (cell ρ b false)^(m-k.val)

theorem law_count (ρ : ℝ) (b : Bool) (x : Tape m) :
    law ρ (fun _ => b) x = like ρ b (count x) := by
  have hc : #{i | ¬ x i = true} = m - (count x).val := by
    have hu := card_filter_add_card_filter_not (s := univ) (fun i => x i = true)
    rw [card_univ, Fintype.card_fin] at hu
    change _ = m - #{i | x i = true}
    omega
  have he (i : Fin m) :
      cell ρ b (x i) = if x i = true then cell ρ b true else cell ρ b false := by
    cases x i <;> simp
  unfold law
  simp_rw [he]
  rw [prod_ite, prod_const, prod_const, hc]
  rfl

def read (u : ℕ) (ρ : ℝ) (k : Fin (m+1)) :=
  let p := like ρ false k
  let q := like ρ true k
  let b := 2 * ((1/2) * q / ((1-1/2)*p + (1/2)*q)) - 1
  (2 * (k.val : ℝ) - m + u * ρ * b) / (m + u : ℝ)

theorem read_count (u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) :
    predict u h h' x = read u ρ (count x) := by
  simp only [predict, seen_count, bias, Row.post, Row.mass, evidence, law_count, read]

theorem loses_order (f : Fin 3 → Bool) : ∃ x : Tape 2, f (count x) ≠ x 0 := by
  let x : Tape 2 := ![true, false]
  let y : Tape 2 := ![false, true]
  have hc : count x = count y := by decide
  by_contra! hf
  exact (by decide : true ≠ false) ((hf x).symm.trans ((congrArg f hc).trans (hf y)))

/-- For an unseen sign, the mean is ρ times the inferred common sign. -/
theorem single_loss (h : 0 ≤ ρ) (h' : ρ < 1) (x : Tape m) (y : ℝ) :
    conditional h h' x (fun _ : Fin 1 => 1) (-y) =
      (ρ * bias h h' x - y)^2 + 1 - (ρ * bias h h' x)^2 := by
  rw [conditional_loss]
  simp
  ring

/-- Share of squared effect explained at a uniformly chosen cell under
the full record. The first m signs are remembered perfectly. -/
def point (m u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :=
  (m + u * (∑ x, (evidence m h h').mass (1/2) x *
    (ρ * bias h h' x)^2) : ℝ) / (m+u : ℝ)

theorem point_eq (m u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :
    point m u h h' = (m + u * ρ^2 * (1-doubt m h h') : ℝ) / (m+u : ℝ) := by
  have hb : (∑ x, (evidence m h h').mass (1/2) x * bias h h' x ^ 2) =
      1 - doubt m h h' := by
    unfold doubt
    simp only [mul_sub, mul_one, sum_sub_distrib, Row.mass_sum]
    ring
  unfold point
  simp_rw [mul_pow, ← mul_assoc, mul_comm _ (ρ^2), mul_assoc (ρ^2)]
  rw [← mul_sum, hb]
  ring

theorem point_le (m u : ℕ) (h : 0 ≤ ρ) (h' : ρ < 1) :
    point m u h h' ≤ ((m : ℝ) + u * ρ^2) / (m+u : ℝ) := by
  rw [point_eq]
  have hd := (uncertainty m h h').1
  have h₀ : 0 ≤ 1-ρ^2 := by nlinarith
  have h₁ : 1 - doubt m h h' ≤ 1 := sub_le_self _ ((pow_nonneg h₀ m).trans hd)
  exact div_le_div_of_nonneg_right
    (add_le_add le_rfl (mul_le_of_le_one_right (by positivity) h₁)) (by positivity)

theorem initial_risk (u : ℕ) (hu : 0 < u) (h : 0 ≤ ρ) (h' : ρ < 1) :
    risk 0 u h h' = ρ^2 + (1-ρ^2)/u := by
  have hd : doubt 0 h h' = 1 := by
    obtain ⟨hl, hb⟩ := uncertainty 0 h h'
    simpa using le_antisymm hb (by simpa using hl)
  rw [summed, hd]
  push_cast
  field_simp
  ring

theorem independent (m u : ℕ) (hu : 0 < m + u) :
    let h : (0:ℝ) ≤ 0 := le_rfl
    let h' : (0:ℝ) < 1 := zero_lt_one
    point m u h h' = (m:ℝ)/(m+u) ∧
    1 - risk m u h h' / risk 0 (m+u) h h' = (m:ℝ)/(m+u) := by
  intro h h'
  have hp : 0 < (m:ℝ)+u := by exact_mod_cast hu
  constructor
  · simp [point_eq]
  · rw [initial_risk _ hu, summed]
    simp
    field_simp
    ring

set_option exponentiation.threshold 500 in
/-- The two numerical claims in item 294. The point upper bound gives
the reader the entire tape. Its competitor keeps a count with 1001
possible values, as proved in read_count. -/
theorem million_cells :
    let h : (0:ℝ) ≤ 1/10 := by norm_num
    let h' : (1:ℝ)/10 < 1 := by norm_num
    point 1000 1047576 h h' ≤ 11 / 1000 ∧
    risk 1000 1047576 h h' ≤ 7 / 1000 * risk 0 1048576 h h' ∧
    Fintype.card (Fin (1000+1)) ≤ 2^10 := by
  intro h h'
  refine ⟨(point_le _ _ h h').trans (by norm_num), ?_, by norm_num⟩
  have hd : doubt 1000 h h' ≤ 66 / 10000 := by
    refine (uncertainty _ h h').2.trans ?_
    rw [show 1000 = 2*500 by rfl, pow_mul, sq_sqrt (by norm_num : (0:ℝ) ≤ 1-(1/10 : ℝ)^2)]
    norm_num
  rw [summed, initial_risk _ (by decide)]
  exact (add_le_add le_rfl (mul_le_mul_of_nonneg_left hd (sq_nonneg _))).trans (by norm_num)

end
end SharedSlope

#print axioms SharedSlope.private_square
#print axioms SharedSlope.bin_gain
#print axioms SharedSlope.tape_affinity
#print axioms SharedSlope.uncertainty
#print axioms SharedSlope.conditional_mass
#print axioms SharedSlope.conditional_loss
#print axioms SharedSlope.mean_loss
#print axioms SharedSlope.optimal
#print axioms SharedSlope.summed
#print axioms SharedSlope.read_count
#print axioms SharedSlope.loses_order
#print axioms SharedSlope.single_loss
#print axioms SharedSlope.point_eq
#print axioms SharedSlope.point_le
#print axioms SharedSlope.initial_risk
#print axioms SharedSlope.million_cells
#print axioms SharedSlope.independent
