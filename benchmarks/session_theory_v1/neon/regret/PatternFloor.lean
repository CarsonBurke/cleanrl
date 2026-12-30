import Mathlib.Tactic

/-!
# What it costs to name a signed pattern

Item 300. The name is uniform on a nonempty finite set. Each candidate
specifies a sign at every observed cell. The observations are independent
flips conditional on the name, with probability (1+ρ)/2 of a match.
The locations are fixed, so one can also condition on an independent
choice of distinct locations. A second visit to a fixed sign does not
supply another independent flip.

The reader may randomize. No separation or distinctness of the candidate
restrictions to the observed cells is needed for the lower bound.
-/

namespace PatternFloor

open Finset Real
noncomputable section

section Test
variable {J X : Type*} [Fintype J] [Fintype X]

/-- Conditional probabilities of reporting each name after each observation. -/
structure Reader (X J : Type*) [Fintype J] where
  report : X → J → ℝ
  nonneg : ∀ x j, 0 ≤ report x j
  total : ∀ x, ∑ j, report x j = 1

def deterministic [DecidableEq J] (guess : X → J) : Reader X J where
  report x j := if guess x = j then 1 else 0
  nonneg := by intros; split <;> norm_num
  total := by intro x; simp

/-- Probability of an incorrect name under the uniform prior. -/
def error (P : J → X → ℝ) (r : Reader X J) : ℝ :=
  (∑ j, ∑ x, P j x * (1 - r.report x j)) / Fintype.card J

private theorem tangent {p q a : ℝ} (hp : 0 < p) (hq : 0 < q) (ha : 0 < a) :
    p * log a ≤ p * log (p / q) + q * a - p := by
  have h := log_le_sub_one_of_pos (div_pos (mul_pos hq ha) hp)
  rw [log_div (by positivity) hp.ne', log_mul hq.ne' ha.ne'] at h
  rw [log_div hp.ne' hq.ne']
  have hh := mul_le_mul_of_nonneg_left h hp.le
  rw [mul_sub p (q * a / p) 1, mul_div_cancel₀ _ hp.ne'] at hh
  linarith

/-- Compare the log scores for a correct report and a wrong report
against a common reference mass q. -/
private theorem test_point {p q t L : ℝ} (hp : 0 < p) (hq : 0 < q) (hL : 0 < L)
    (ht : 0 ≤ t) (ht' : t ≤ 1) :
    p * (log L - log 2) - p * (1 - t) * log L ≤
      p * log (p / q) + q * ((1 + L * t) / 2) - p := by
  have h₁ := tangent hp hq (show 0 < L / 2 by positivity)
  have h₀ := tangent hp hq (show (0 : ℝ) < 1 / 2 by norm_num)
  rw [log_div hL.ne' (by norm_num)] at h₁
  rw [log_div one_ne_zero (by norm_num), log_one] at h₀
  linarith only [mul_le_mul_of_nonneg_left h₁ ht,
    mul_le_mul_of_nonneg_left h₀ (sub_nonneg.mpr ht'), mul_nonneg hq.le ht]

/-- A finite Fano bound using any one reference law Q. The test pays
L/2 on a correct name and 1/2 on an error. Its reference mean is ≤ 1. -/
theorem fano [Nonempty J] (P : J → X → ℝ) (Q : X → ℝ) (r : Reader X J) (D : ℝ)
    (hp : ∀ j x, 0 < P j x) (hq : ∀ x, 0 < Q x)
    (hP : ∀ j, ∑ x, P j x = 1) (hQ : ∑ x, Q x = 1)
    (hD : ∀ j, ∑ x, P j x * log (P j x / Q x) ≤ D) :
    (1 - error P r) * log (Fintype.card J) - log 2 ≤ D := by
  let L := (Fintype.card J : ℝ)
  have hL : 0 < L := by unfold L; positivity
  have hr (x : X) (j : J) : r.report x j ≤ 1 :=
    (single_le_sum (f := r.report x) (fun i _ => r.nonneg x i) (mem_univ j)).trans_eq (r.total x)
  have hsum : ∑ j, ∑ x, P j x = L := by simp [hP, L]
  have href : (∑ j, ∑ x, Q x * ((1 + L * r.report x j) / 2)) = L := by
    rw [sum_comm]
    have hx (x : X) : (∑ j, Q x * ((1 + L * r.report x j) / 2)) = Q x * L := by
      rw [← mul_sum, ← sum_div, sum_add_distrib, ← mul_sum, r.total,
        sum_const, card_univ, nsmul_eq_mul]
      unfold L
      ring
    simp_rw [hx]
    rw [← sum_mul, hQ, one_mul]
  have hk : (∑ j, ∑ x, P j x * log (P j x / Q x)) ≤ L * D := by
    simpa [L] using sum_le_sum (s := univ) (fun j _ => hD j)
  have h := sum_le_sum (s := univ) (fun j _ => sum_le_sum (s := univ)
    (fun x _ => test_point (hp j x) (hq x) hL (r.nonneg x j) (hr x j)))
  simp only [sum_sub_distrib, sum_add_distrib, ← sum_mul] at h
  rw [hsum, href] at h
  unfold error
  change (1 - _ / L) * log L - log 2 ≤ D
  field_simp
  linarith

end Test

section Signs

/-- Bool represents a sign. `true` denotes +1, `false` denotes -1. -/
def cell (ρ : ℝ) (s x : Bool) : ℝ := if x = s then (1 + ρ) / 2 else (1 - ρ) / 2

def info (ρ : ℝ) := (1 + ρ) / 2 * log (1 + ρ) + (1 - ρ) / 2 * log (1 - ρ)

theorem cell_total (ρ : ℝ) (s : Bool) : ∑ x, cell ρ s x = 1 := by
  cases s <;> simp [cell] <;> ring

theorem cell_pos {ρ : ℝ} (h : 0 ≤ ρ) (h' : ρ < 1) (s x : Bool) : 0 < cell ρ s x := by
  unfold cell
  split <;> linarith

theorem cell_info (ρ : ℝ) (s : Bool) :
    (∑ x, cell ρ s x * log (cell ρ s x / (1 / 2))) = info ρ := by
  cases s <;> simp [cell, info]
  ring

theorem info_le {ρ : ℝ} (h : 0 ≤ ρ) (h' : ρ < 1) : info ρ ≤ ρ ^ 2 := by
  have ha : 0 < 1 + ρ := by positivity
  have hb : 0 < 1 - ρ := sub_pos.mpr h'
  unfold info
  linarith only [mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos ha) ha.le,
    mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos hb) hb.le]

variable {I : Type*} [Fintype I]

/-- Likelihood of a complete set of observed signs for one candidate. -/
def law (ρ : ℝ) (s x : I → Bool) : ℝ := ∏ i, cell ρ (s i) (x i)

theorem law_pos {ρ : ℝ} (h : 0 ≤ ρ) (h' : ρ < 1) (s x : I → Bool) :
    0 < law ρ s x := prod_pos fun _ _ => cell_pos h h' _ _

variable [DecidableEq I]

theorem law_total (ρ : ℝ) (s : I → Bool) : ∑ x, law ρ s x = 1 := by
  unfold law
  rw [← Fintype.prod_sum (fun i x => cell ρ (s i) x)]
  simp only [cell_total, prod_const_one]

private theorem marginal (ρ : ℝ) (s : I → Bool) (i : I) (g : Bool → ℝ) :
    (∑ x, law ρ s x * g (x i)) = ∑ b, cell ρ (s i) b * g b := by
  let f (j : I) (b : Bool) := cell ρ (s j) b * (if i = j then g b else 1)
  have hp (x : I → Bool) : (∏ j, f j (x j)) = law ρ s x * g (x i) := by
    simp only [f, law, prod_mul_distrib, Fintype.prod_ite_eq]
  have hs (j : I) : (∑ b, f j b) =
      if i = j then ∑ b, cell ρ (s i) b * g b else 1 := by
    by_cases h : i = j
    · subst j; simp [f]
    · simp only [f, ite_eq_right h, mul_one, cell_total]
  simp_rw [← hp]
  rw [← Fintype.prod_sum f]
  simp_rw [hs]
  simp

/-- The reference experiment has independent fair signs. -/
def fair (_x : I → Bool) : ℝ := ∏ _i : I, (1/2 : ℝ)

theorem fair_total : ∑ x : I → Bool, fair x = 1 := by
  have e (x : I → Bool) : fair x = law 0 (fun _ => false) x := by
    simp [fair, law, cell]
  simp_rw [e]
  exact law_total _ _

/-- Exact information relative to the fair reference, in nats. -/
theorem law_info {ρ : ℝ} (h : 0 ≤ ρ) (h' : ρ < 1) (s : I → Bool) :
    (∑ x, law ρ s x * log (law ρ s x / fair x)) = Fintype.card I * info ρ := by
  have e (x : I → Bool) : log (law ρ s x / fair x) =
      ∑ i, log (cell ρ (s i) (x i) / (1 / 2)) := by
    unfold law fair
    rw [← prod_div_distrib]
    exact log_prod fun i _ => (div_pos (cell_pos h h' _ _) (by norm_num : (0 : ℝ) < 1/2)).ne'
  simp_rw [e, mul_sum]
  rw [sum_comm]
  have hi (i : I) :
      (∑ x, law ρ s x * log (cell ρ (s i) (x i) / (1/2))) = info ρ :=
    (marginal ρ s i (fun b => log (cell ρ (s i) b / (1/2)))).trans (cell_info ρ (s i))
  simp only [hi, sum_const, card_univ, nsmul_eq_mul]

variable {J : Type*} [Fintype J] [Nonempty J]

/-- Keep the exact information in each sign before applying the simpler
quadratic bound. -/
theorem information_bound {ρ : ℝ} (h : 0 ≤ ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) :
    (1 - error (fun j => law ρ (s j)) r) * log (Fintype.card J) - log 2 ≤
      Fintype.card I * info ρ :=
  fano _ fair r _ (fun j => law_pos h h' (s j)) (fun _ => prod_pos fun _ _ => by norm_num)
    (fun j => law_total ρ (s j)) fair_total (fun j => (law_info h h' (s j)).le)

/-- Naming equally likely signed patterns costs at least the indicated
number of observations, even for a randomized reporting rule. -/
theorem identification {ρ : ℝ} (h : 0 ≤ ρ) (h' : ρ < 1)
    (s : J → I → Bool) (r : Reader (I → Bool) J) :
    (1 - error (fun j => law ρ (s j)) r) * log (Fintype.card J) - log 2 ≤
      Fintype.card I * ρ ^ 2 := by
  exact (information_bound h h' s r).trans
    (mul_le_mul_of_nonneg_left (info_le h h') (by positivity))

end Signs
end
end PatternFloor

#print axioms PatternFloor.fano
#print axioms PatternFloor.law_info
#print axioms PatternFloor.information_bound
#print axioms PatternFloor.identification
