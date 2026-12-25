import Mathlib.Tactic
import Mathlib.LinearAlgebra.Pi

/-!
Tightness of `d Δ` for EVERY policy (not only optimism). Behaviors: a safe one with return 0 (feature 0) and `d`
risky ones (features = unit vectors), so the return is linear in dimension `d`. World `none`: every risky behavior
returns -1. World `some i`: risky behavior `i` returns `η > 0`, the others -1. All ranges are at most `1 + η`.
Prior: `1 - ρ` on `none`, `ρ / d` on each `some i`.
-/
open Finset

namespace NeonSafe

variable {d : ℕ}

def rew (η : ℝ) (w a : Option (Fin d)) : ℝ :=
  match a with
  | none => 0
  | some j => if w = some j then η else -1

/-- The problem is linear with features `0` and the unit vectors of `ℝ^d`. -/
def feat (a : Option (Fin d)) : Fin d → ℝ := match a with
  | none => 0
  | some j => Pi.single j 1
def theta (η : ℝ) (w : Option (Fin d)) : Fin d → ℝ := fun j => if w = some j then η else -1
theorem is_linear (η : ℝ) (w a : Option (Fin d)) : ∑ k, theta η w k * feat a k = rew η w a := by
  cases a with
  | none => simp [feat, rew]
  | some j => simp [feat, rew, theta, Pi.single_apply]

def best (η : ℝ) (w : Option (Fin d)) : ℝ := if w = none then 0 else η

theorem le_best (η : ℝ) (hη : 0 < η) (w a : Option (Fin d)) : rew η w a ≤ best η w := by
  cases a <;> cases w <;> simp only [rew, best] <;> split_ifs <;> simp_all <;> linarith

/-- Largest possible per-episode loss, in every world. -/
theorem gap_le (η : ℝ) (hη : 0 < η) (w a : Option (Fin d)) : best η w - rew η w a ≤ 1 + η := by
  cases a <;> cases w <;> simp only [rew, best] <;> split_ifs <;> simp_all <;> linarith

def hist (η : ℝ) (π : List ℝ → Option (Fin d)) (w : Option (Fin d)) : ℕ → List ℝ
  | 0 => []
  | t + 1 => hist η π w t ++ [rew η w (π (hist η π w t))]

def regret (η : ℝ) (π : List ℝ → Option (Fin d)) (w : Option (Fin d)) (N : ℕ) : ℝ :=
  ∑ t ∈ range N, (best η w - rew η w (π (hist η π w t)))

/-- Risky behaviors tried within `N` episodes when all of them are bad. -/
def tried (η : ℝ) (π : List ℝ → Option (Fin d)) (N : ℕ) : Finset (Fin d) :=
  univ.filter fun i => ∃ t ∈ range N, π (hist η π none t) = some i

theorem hist_eq (η : ℝ) (π : List ℝ → Option (Fin d)) (N : ℕ) (i : Fin d) (hi : i ∉ tried η π N) (t : ℕ)
    (ht : t ≤ N) : hist η π (some i) t = hist η π none t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have h := ih (Nat.le_of_succ_le ht)
    have hne : π (hist η π none t) ≠ some i := by
      intro h'; exact hi (by simp only [tried, mem_filter, mem_univ, true_and]; exact ⟨t, mem_range.mpr ht, h'⟩)
    simp only [hist, h]
    congr 2
    cases ha : π (hist η π none t) with
    | none => rfl
    | some j =>
      have : i ≠ j := fun hij => hne (by rw [ha, hij])
      simp [rew, this]

theorem regret_untried (η : ℝ) (π : List ℝ → Option (Fin d)) (N : ℕ) (i : Fin d)
    (hi : i ∉ tried η π N) : N * η ≤ regret η π (some i) N := by
  unfold regret
  calc N * η = ∑ _t ∈ range N, η := by simp
    _ ≤ _ := by
      refine sum_le_sum fun t ht => ?_
      rw [hist_eq η π N i hi t (mem_range.mp ht).le]
      have hne : π (hist η π none t) ≠ some i := by
        intro h'; exact hi (by simp only [tried, mem_filter, mem_univ, true_and]; exact ⟨t, ht, h'⟩)
      cases ha : π (hist η π none t) with
      | none => simp [best, rew]
      | some j =>
        have : i ≠ j := fun hij => hne (by rw [ha, hij])
        simp [best, rew, this]

theorem regret_none (η : ℝ) (π : List ℝ → Option (Fin d)) (N : ℕ) :
    ((tried η π N).card : ℝ) ≤ regret η π none N := by
  classical
  have hsub : (tried η π N).image some ⊆
      ((range N).filter fun t => π (hist η π none t) ≠ none).image fun t => π (hist η π none t) := by
    intro a ha
    obtain ⟨i, hi, rfl⟩ := mem_image.mp ha
    simp only [tried, mem_filter, mem_univ, true_and] at hi
    obtain ⟨t, ht, h⟩ := hi
    exact mem_image.mpr ⟨t, mem_filter.mpr ⟨ht, by rw [h]; simp⟩, h⟩
  have h1 : (tried η π N).card ≤ ((range N).filter fun t => π (hist η π none t) ≠ none).card := by
    rw [← card_image_of_injective _ (Option.some_injective _)]
    exact (card_le_card hsub).trans card_image_le
  refine (Nat.cast_le.mpr h1).trans ?_
  unfold regret
  rw [card_eq_sum_ones, Nat.cast_sum, sum_filter]
  refine sum_le_sum fun t _ => ?_
  cases ha : π (hist η π none t) <;> simp [best, rew]

theorem regret_nonneg (η : ℝ) (hη : 0 < η) (π : List ℝ → Option (Fin d)) (w : Option (Fin d)) (N : ℕ) :
    0 ≤ regret η π w N := sum_nonneg fun _ _ => sub_nonneg.mpr (le_best η hη w _)

/-- S1. Every deterministic history-dependent policy, hence also the Bayes-adaptive optimum, has expected regret at
least `(1 - ρ) d` against the clairvoyant once `N ≥ d / (ρ η)`. With `Δ = 1 + η` the ratio to `d Δ` is
`(1 - ρ) / (1 + η)`, which tends to 1. -/
theorem bayes_regret_ge (η ρ : ℝ) (hη : 0 < η) (hρ0 : 0 < ρ) (hd : 0 < d)
    (π : List ℝ → Option (Fin d)) (N : ℕ) (hN : d ≤ ρ * η * N) (hρ1 : ρ ≤ 1) :
    (1 - ρ) * d ≤ (1 - ρ) * regret η π none N + ∑ i, ρ / d * regret η π (some i) N := by
  classical
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have h1 := mul_le_mul_of_nonneg_left (regret_none η π N) (sub_nonneg.mpr hρ1)
  have h2 : ((d : ℝ) - (tried η π N).card) ≤ ∑ i, ρ / d * regret η π (some i) N := by
    have hc : ((tried η π N)ᶜ.card : ℝ) = d - (tried η π N).card := by
      rw [card_compl, Fintype.card_fin, Nat.cast_sub]
      simpa using card_le_univ (tried η π N)
    calc (d : ℝ) - (tried η π N).card = ∑ _i ∈ (tried η π N)ᶜ, (1 : ℝ) := by simp [← hc]
      _ ≤ ∑ i ∈ (tried η π N)ᶜ, ρ / d * regret η π (some i) N := by
        refine sum_le_sum fun i hi => ?_
        have h3 := regret_untried η π N i (mem_compl.mp hi)
        calc (1 : ℝ) ≤ ρ / d * (N * η) := by
              rw [div_mul_eq_mul_div, le_div_iff₀ hd']; linarith
          _ ≤ _ := mul_le_mul_of_nonneg_left h3 (by positivity)
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ =>
          mul_nonneg (by positivity) (regret_nonneg η hη π _ N)
  have h4 : ((tried η π N).card : ℝ) ≤ d := by
    have := card_le_univ (tried η π N); rw [Fintype.card_fin] at this; exact_mod_cast this
  nlinarith

/-- Concrete instance: d = 100, ρ = η = 1/100, N = 1 000 000: every policy loses at least 99, and d Δ = 101. -/
example (π : List ℝ → Option (Fin 100)) :
    (99 : ℝ) ≤ (1 - 1 / 100) * regret (1 / 100) π none 1000000 +
      ∑ i, (1 / 100) / ((100 : ℕ) : ℝ) * regret (1 / 100) π (some i) 1000000 := by
  have := bayes_regret_ge (d := 100) (1 / 100) (1 / 100) (by norm_num) (by norm_num) (by norm_num) π 1000000
    (by norm_num) (by norm_num)
  refine le_trans (by norm_num) this

end NeonSafe

#print axioms NeonSafe.is_linear
#print axioms NeonSafe.gap_le
#print axioms NeonSafe.bayes_regret_ge
