import PatternFloor

/-!
# Identifying a signed pattern from distinct cells

Item 300, upper bound. The fixed observed locations index independent
signs under each candidate, as in PatternFloor. The result is conditional
on any one true name. A reader may resolve likelihood ties arbitrarily,
including at random. The bound uses only differences on the observed cells.
-/

namespace PatternUpper

open PatternFloor Finset Real
noncomputable section

variable {I J : Type*} [Fintype I] [Fintype J]

def disagreements (s t : I → Bool) := (univ.filter fun i => s i ≠ t i).card

/-- Every reported name maximizes the likelihood on the supplied record. -/
def MaximumLikelihood (ρ : ℝ) (s : J → I → Bool) (r : Reader (I → Bool) J) :=
  ∀ x j, 0 < r.report x j → ∀ k, law ρ (s k) x ≤ law ρ (s j) x

def Nearest (s : J → I → Bool) (r : Reader (I → Bool) J) :=
  ∀ x j, 0 < r.report x j → ∀ k, disagreements (s j) x ≤ disagreements (s k) x

/-- The log likelihood is affine in the number of disagreements. -/
theorem log_law {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1) (s x : I → Bool) :
    log (law ρ s x) = Fintype.card I * log ((1+ρ)/2) -
      disagreements s x * (log ((1+ρ)/2) - log ((1-ρ)/2)) := by
  have he (i : I) : log (cell ρ (s i) (x i)) =
      log ((1+ρ)/2) - if s i ≠ x i then log ((1+ρ)/2) - log ((1-ρ)/2) else 0 := by
    by_cases hi : s i = x i
    · simp [cell, hi]
    · simp [cell, hi, Ne.symm hi]
  rw [law, log_prod (fun i _ => (cell_pos h.le h' (s i) (x i)).ne')]
  simp_rw [he]
  rw [sum_sub_distrib, ← sum_filter, sum_const, sum_const, card_univ,
    nsmul_eq_mul, nsmul_eq_mul, disagreements]

theorem ranking {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1) (s t x : I → Bool) :
    law ρ t x ≤ law ρ s x ↔ disagreements s x ≤ disagreements t x := by
  have hc : 0 < log ((1+ρ)/2) - log ((1-ρ)/2) :=
    sub_pos.mpr (log_lt_log (by linarith) (by linarith))
  rw [← log_le_log_iff (law_pos h.le h' _ _) (law_pos h.le h' _ _),
    log_law h h', log_law h h', sub_le_sub_iff_left, mul_le_mul_iff_left₀ hc, Nat.cast_le]

/-- The same minimum-disagreement readers work at every common positive
strength below one, without being told its value. -/
theorem maximum_iff_nearest {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) :
    MaximumLikelihood ρ s r ↔ Nearest s r := by
  simp only [MaximumLikelihood, Nearest, ranking h h']

/-- A single deterministic choice among ties suffices for all strengths. -/
theorem nearest_exists [Nonempty J] [DecidableEq J] (s : J → I → Bool) :
    ∃ guess : (I → Bool) → J, Nearest s (deterministic guess) := by
  have best (x : I → Bool) : ∃ j, ∀ k, disagreements (s j) x ≤ disagreements (s k) x := by
    obtain ⟨j, _, hj⟩ := exists_min_image univ (fun j => disagreements (s j) x)
      univ_nonempty
    exact ⟨j, fun k => hj k (mem_univ k)⟩
  choose guess hg using best
  refine ⟨guess, fun x j hj k => ?_⟩
  have h : guess x = j := by
    by_contra hn
    simp [deterministic, hn] at hj
  rw [← h]
  exact hg x k

private theorem cell_affinity {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1) (s t : Bool) :
    (∑ x, √(cell ρ s x * cell ρ t x)) = if s ≠ t then √(1 - ρ^2) else 1 := by
  by_cases he : s = t
  · subst t
    simp only [ne_eq, not_true_eq_false, ite_false, ← sq,
      Real.sqrt_sq (cell_pos h.le h' _ _).le, cell_total]
  · have hm (x : Bool) : cell ρ s x * cell ρ t x = (1 - ρ^2)/4 := by
      cases s <;> cases t <;> cases x <;> simp [cell] at he ⊢ <;> ring
    have hn : 0 ≤ 1 - ρ^2 := by nlinarith
    rw [ite_eq_left he, Fintype.sum_bool, hm, hm]
    apply (sq_eq_sq₀ (by positivity) (by positivity)).mp
    nlinarith [Real.sq_sqrt hn,
      Real.sq_sqrt (div_nonneg hn (by norm_num : (0 : ℝ) ≤ 4))]

variable [DecidableEq I]

/-- Equal signs contribute a factor of one. Each distinct location
on which the patterns disagree contributes exactly √(1-ρ²). -/
theorem affinity {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1) (s t : I → Bool) :
    (∑ x, √(law ρ s x * law ρ t x)) = (√(1 - ρ^2)) ^ disagreements s t := by
  have he (x : I → Bool) : √(law ρ s x * law ρ t x) =
      ∏ i, √(cell ρ (s i) (x i) * cell ρ (t i) (x i)) := by
    unfold law
    rw [← prod_mul_distrib]
    exact Real.sqrt_prod _ fun i _ =>
      mul_nonneg (cell_pos h.le h' _ _).le (cell_pos h.le h' _ _).le
  simp_rw [he]
  rw [← Fintype.prod_sum (fun i b => √(cell ρ (s i) b * cell ρ (t i) b))]
  simp_rw [cell_affinity h h']
  rw [← prod_filter, prod_const, disagreements]

def errorAt (ρ : ℝ) (s : J → I → Bool) (r : Reader (I → Bool) J) (j : J) :=
  ∑ x, law ρ (s j) x * (1 - r.report x j)

/-- Charge only the competing names, retaining their individual distances. -/
theorem by_rival [DecidableEq J] {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) (hr : MaximumLikelihood ρ s r) (j : J) :
    errorAt ρ s r j ≤
      ∑ k ∈ univ.erase j, (√(1 - ρ^2)) ^ disagreements (s j) (s k) := by
  have he (x : I → Bool) : 1 - r.report x j = ∑ k ∈ univ.erase j, r.report x k := by
    have hx := sum_erase_add univ (r.report x) (mem_univ j)
    rw [r.total] at hx
    linarith
  unfold errorAt
  simp_rw [he, mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun k _ => ?_
  rw [← affinity h h']
  refine sum_le_sum fun x _ => ?_
  rcases (r.nonneg x k).eq_or_lt with h0 | hpos
  · rw [← h0, mul_zero]
    exact Real.sqrt_nonneg _
  have hk : r.report x k ≤ 1 :=
    (single_le_sum (f := r.report x) (fun i _ => r.nonneg x i) (mem_univ k)).trans_eq (r.total x)
  have hp := (law_pos h.le h' (s j) x).le
  refine (mul_le_of_le_one_right hp hk).trans (Real.le_sqrt_of_sq_le ?_)
  rw [sq]
  exact mul_le_mul_of_nonneg_left (hr x k hpos j) hp

private theorem count_rivals {ρ A : ℝ} (h : 0 < ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) (hr : MaximumLikelihood ρ s r) (j : J)
    (hb : ∀ k, k ≠ j → (√(1 - ρ^2)) ^ disagreements (s j) (s k) ≤ A) :
    errorAt ρ s r j ≤ (Fintype.card J - 1 : ℝ) * A := by
  classical
  have : Nonempty J := ⟨j⟩
  have hc : 1 ≤ Fintype.card J := Fintype.card_pos
  refine (by_rival h h' s r hr j).trans ?_
  calc
    _ ≤ ∑ _k ∈ univ.erase j, A := sum_le_sum fun k hk => hb k (mem_erase.mp hk).1
    _ = _ := by
      rw [sum_const, nsmul_eq_mul, card_erase_of_mem (mem_univ j), card_univ,
        Nat.cast_sub hc, Nat.cast_one]

/-- Conditional error when every rival differs on at least hmin observed cells. -/
theorem upper {ρ : ℝ} (h : 0 < ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) (hr : MaximumLikelihood ρ s r) (j : J)
    {hmin : ℕ} (hd : ∀ k, k ≠ j → hmin ≤ disagreements (s j) (s k)) :
    errorAt ρ s r j ≤ (Fintype.card J - 1 : ℝ) * (√(1 - ρ^2)) ^ hmin := by
  have hb : √(1 - ρ^2) ≤ 1 := Real.sqrt_le_iff.mpr ⟨zero_le_one, by nlinarith⟩
  exact count_rivals h h' s r hr j fun k hk =>
    pow_le_pow_of_le_one (Real.sqrt_nonneg _) hb (hd k hk)

private theorem affinity_exp (ρ : ℝ) (n : ℕ) :
    (√(1 - ρ^2)) ^ n ≤ exp (-(n : ℝ) * ρ^2 / 2) := by
  have hb : √(1 - ρ^2) ≤ exp (-ρ^2 / 2) := by
    refine Real.sqrt_le_iff.mpr ⟨(exp_pos _).le, ?_⟩
    rw [sq (exp _), ← exp_add, show -ρ^2 / 2 + -ρ^2 / 2 = -ρ^2 by ring]
    linarith [Real.add_one_le_exp (-ρ^2)]
  refine (pow_le_pow_left₀ (Real.sqrt_nonneg _) hb n).trans_eq ?_
  rw [← exp_natCast_mul]
  congr 1
  ring

/-- Exponential bound for a real lower bound D on the number of differences. -/
theorem exponential {ρ D : ℝ} (h : 0 < ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) (hr : MaximumLikelihood ρ s r) (j : J)
    (hd : ∀ k, k ≠ j → D ≤ disagreements (s j) (s k)) :
    errorAt ρ s r j ≤ (Fintype.card J - 1 : ℝ) * exp (-D * ρ^2 / 2) := by
  refine count_rivals h h' s r hr j fun k hk => (affinity_exp _ _).trans ?_
  apply Real.exp_le_exp.mpr
  linarith [mul_le_mul_of_nonneg_right (hd k hk) (sq_nonneg ρ)]

/-- Item 300. A fraction d of disagreements on the observed cells suffices
when m d ρ² ≥ 2 log ((L-1)/ε). The name may be chosen by counting mismatches. -/
theorem sufficient {ρ d ε : ℝ} (h : 0 < ρ) (h' : ρ < 1) (he : 0 < ε)
    (s : J → I → Bool) (r : Reader (I → Bool) J) (hr : Nearest s r) (j : J)
    (hL : 1 < Fintype.card J)
    (hd : ∀ k, k ≠ j → Fintype.card I * d ≤ disagreements (s j) (s k))
    (hm : 2 * log ((Fintype.card J - 1 : ℝ) / ε) ≤ Fintype.card I * d * ρ^2) :
    errorAt ρ s r j ≤ ε := by
  have ha : 0 < (Fintype.card J - 1 : ℝ) :=
    sub_pos.mpr (by exact_mod_cast hL)
  refine (exponential h h' s r ((maximum_iff_nearest h h' s r).mpr hr) j hd).trans ?_
  have hb := Real.exp_le_exp.mpr (show -(Fintype.card I * d) * ρ^2 / 2 ≤
      -log ((Fintype.card J - 1 : ℝ) / ε) by linarith)
  rw [exp_neg, exp_log (div_pos ha he), inv_div] at hb
  exact (mul_le_mul_of_nonneg_left hb ha.le).trans_eq (mul_div_cancel₀ _ ha.ne')

end
end PatternUpper

#print axioms PatternUpper.ranking
#print axioms PatternUpper.maximum_iff_nearest
#print axioms PatternUpper.nearest_exists
#print axioms PatternUpper.affinity
#print axioms PatternUpper.by_rival
#print axioms PatternUpper.upper
#print axioms PatternUpper.exponential
#print axioms PatternUpper.sufficient
