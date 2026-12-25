import Mathlib.Tactic
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Algebra.BigOperators.Intervals

/-!
Lower bound for EVERY policy. `d + 1` behaviors, `d + 1` worlds; in world `i` behavior `i` returns `1 - 1/(d+1)`
and all others `-1/(d+1)`. This is a linear-return problem in dimension exactly `d` with range exactly 1.
-/
open Finset

namespace NeonNeedle

variable {d : ℕ}

/-- Return of behavior `j` in world `i`. -/
noncomputable def rew (i j : Fin (d + 1)) : ℝ := if j = i then 1 - 1 / (d + 1) else -(1 / (d + 1))

/-- The feature space: vectors of length `d+1` summing to zero. -/
def sumMap (d : ℕ) : (Fin (d + 1) → ℝ) →ₗ[ℝ] ℝ := ∑ i, LinearMap.proj i
abbrev V (d : ℕ) := LinearMap.ker (sumMap d)

theorem finrank_V (d : ℕ) : Module.finrank ℝ (V d) = d := by
  have hsurj : Function.Surjective (sumMap d) := by
    intro c
    exact ⟨Pi.single 0 c, by simp [sumMap, LinearMap.sum_apply]⟩
  change Module.finrank ℝ (LinearMap.ker (sumMap d)) = d
  have h := LinearMap.finrank_range_add_finrank_ker (sumMap d)
  rw [LinearMap.range_eq_top.mpr hsurj, finrank_top, Module.finrank_self, Module.finrank_fin_fun] at h
  omega

noncomputable def feat (j : Fin (d + 1)) : V d :=
  ⟨fun k => (if j = k then 1 else 0) - 1 / (d + 1), by
    have : (d : ℝ) + 1 ≠ 0 := by positivity
    simp [sumMap, LinearMap.sum_apply, sum_sub_distrib, this]⟩

def world (i : Fin (d + 1)) : V d →ₗ[ℝ] ℝ := (LinearMap.proj i).comp (Submodule.subtype _)

/-- The problem really is linear in dimension `d`. -/
theorem is_linear (i j : Fin (d + 1)) : world i (feat j) = rew i j := by
  simp only [world, feat, rew, LinearMap.comp_apply, Submodule.subtype_apply, LinearMap.proj_apply]
  split_ifs <;> ring

/-- History of observed returns when deterministic policy `π` acts in world `i`. -/
noncomputable def hist (π : List ℝ → Fin (d + 1)) (i : Fin (d + 1)) : ℕ → List ℝ
  | 0 => []
  | t + 1 => hist π i t ++ [rew i (π (hist π i t))]

/-- Regret after `N` episodes against the best behavior of world `i`. -/
noncomputable def regret (π : List ℝ → Fin (d + 1)) (i : Fin (d + 1)) (N : ℕ) : ℝ :=
  ∑ t ∈ range N, (rew i i - rew i (π (hist π i t)))

/-- What `π` does while it has only seen misses. -/
noncomputable def blind (π : List ℝ → Fin (d + 1)) (t : ℕ) : Fin (d + 1) :=
  π (List.replicate t (-(1 / ((d : ℝ) + 1))))

theorem hist_blind (π : List ℝ → Fin (d + 1)) (i : Fin (d + 1)) (t : ℕ) (h : ∀ s < t, blind π s ≠ i) :
    hist π i t = List.replicate t (-(1 / ((d : ℝ) + 1))) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    have ht := ih fun s hs => h s (Nat.lt_succ_of_lt hs)
    have hb : π (List.replicate t (-(1 / ((d : ℝ) + 1)))) ≠ i := h t (Nat.lt_succ_self t)
    simp only [hist]
    rw [ht, List.replicate_succ']
    simp only [rew, hb, ite_false]

theorem gap_nonneg (i j : Fin (d + 1)) : 0 ≤ rew i i - rew i j := by
  unfold rew; split_ifs <;> simp_all

open Classical in
theorem regret_ge_card (π : List ℝ → Fin (d + 1)) (i : Fin (d + 1)) (N : ℕ) :
    (((range N).filter fun t => ∀ s ≤ t, blind π s ≠ i).card : ℝ) ≤ regret π i N := by
  unfold regret
  rw [card_eq_sum_ones, Nat.cast_sum, sum_filter]
  refine sum_le_sum fun t _ => ?_
  split_ifs with h
  · have hb : blind π t ≠ i := h t le_rfl
    rw [hist_blind π i t fun s hs => h s hs.le]
    have hb' : π (List.replicate t (-(1 / ((d : ℝ) + 1)))) ≠ i := hb
    have h1 : rew i (π (List.replicate t (-(1 / ((d : ℝ) + 1))))) = -(1 / ((d : ℝ) + 1)) := ite_eq_right hb'
    have h2 : rew i i = 1 - 1 / ((d : ℝ) + 1) := ite_eq_left rfl
    rw [h1, h2]; push_cast; linarith
  · exact gap_nonneg _ _

open Classical in
theorem card_unseen (π : List ℝ → Fin (d + 1)) (t : ℕ) :
    d - t ≤ (univ.filter fun i : Fin (d + 1) => ∀ s ≤ t, blind π s ≠ i).card := by
  have hsub : (univ : Finset (Fin (d + 1))) \ (range (t + 1)).image (blind π) ⊆
      univ.filter fun i => ∀ s ≤ t, blind π s ≠ i := by
    intro i hi
    simp only [mem_sdiff, mem_univ, true_and, mem_image, mem_range, not_exists, not_and] at hi
    simp only [mem_filter, mem_univ, true_and]
    exact fun s hs => hi s (Nat.lt_succ_of_le hs)
  have h1 := card_le_card hsub
  have h2 := le_card_sdiff ((range (t + 1)).image (blind π)) (univ : Finset (Fin (d + 1)))
  have h3 : ((range (t + 1)).image (blind π)).card ≤ t + 1 := card_image_le.trans (by simp)
  rw [card_univ, Fintype.card_fin] at h2
  omega

/-- N1. Bayes lower bound: under the uniform prior every deterministic history-dependent policy has expected
regret at least `d Δ / 2` (Δ = 1), for every number of episodes `N ≥ d`. -/
theorem bayes_regret_ge (π : List ℝ → Fin (d + 1)) (N : ℕ) (hN : d ≤ N) :
    (d : ℝ) / 2 ≤ (∑ i, regret π i N) / (d + 1) := by
  classical
  have h1 : (∑ t ∈ range N, (d - t) : ℕ) ≤
      ∑ i : Fin (d + 1), ((range N).filter fun t => ∀ s ≤ t, blind π s ≠ i).card := by
    simp_rw [card_filter]
    rw [sum_comm]
    refine sum_le_sum fun t _ => ?_
    rw [← card_filter]
    exact card_unseen π t
  have h2 : (∑ t ∈ range (d + 1), (d - t) : ℕ) ≤ ∑ t ∈ range N, (d - t) := by
    rw [sum_range_succ, Nat.sub_self, add_zero]
    exact sum_le_sum_of_subset (range_mono hN)
  have h3 : (∑ t ∈ range (d + 1), (d - t)) * 2 = (d + 1) * d := by
    have := sum_range_reflect (fun k => k) (d + 1)
    simp only [Nat.add_sub_cancel] at this
    rw [this, sum_range_id_mul_two, Nat.add_sub_cancel]
  have h4 : ((∑ t ∈ range N, (d - t) : ℕ) : ℝ) ≤ ∑ i, regret π i N := by
    refine le_trans (Nat.cast_le.mpr h1) ?_
    rw [Nat.cast_sum]
    exact sum_le_sum fun i _ => regret_ge_card π i N
  have h5 : (((d + 1) * d : ℕ) : ℝ) ≤ (∑ i, regret π i N) * 2 := by
    rw [← h3]; push_cast at h4 ⊢
    have h2' : ((∑ t ∈ range (d + 1), (d - t) : ℕ) : ℝ) ≤ ((∑ t ∈ range N, (d - t) : ℕ) : ℝ) := by
      exact_mod_cast h2
    push_cast at h2'
    linarith
  rw [div_le_div_iff₀ (by norm_num) (by positivity)]
  push_cast at h5
  linarith

/-- N1'. Randomised policies (mixtures of deterministic ones) do no better. -/
theorem bayes_regret_ge_randomized {Ω : Type*} [Fintype Ω] (w : Ω → ℝ) (hw : ∀ ω, 0 ≤ w ω)
    (hsum : ∑ ω, w ω = 1) (π : Ω → List ℝ → Fin (d + 1)) (N : ℕ) (hN : d ≤ N) :
    (d : ℝ) / 2 ≤ ∑ ω, w ω * ((∑ i, regret (π ω) i N) / (d + 1)) := by
  calc (d : ℝ) / 2 = ∑ ω, w ω * ((d : ℝ) / 2) := by rw [← sum_mul, hsum, one_mul]
    _ ≤ _ := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (bayes_regret_ge (π ω) N hN) (hw ω)

/-- N2. Worst case: every deterministic policy has a world where it loses the full `d Δ`.
So `d Δ` cannot be improved for any deterministic policy, optimism included. -/
theorem worst_case_regret_ge (π : List ℝ → Fin (d + 1)) (N : ℕ) (hN : d ≤ N) :
    ∃ i, (d : ℝ) ≤ regret π i N := by
  classical
  have hcard : ((range d).image (blind π)).card < (univ : Finset (Fin (d + 1))).card := by
    rw [card_univ, Fintype.card_fin]
    exact Nat.lt_succ_of_le (card_image_le.trans (by simp))
  obtain ⟨i, _, hi⟩ := exists_mem_notMem_of_card_lt_card hcard
  refine ⟨i, le_trans ?_ (regret_ge_card π i N)⟩
  have : range d ⊆ (range N).filter fun t => ∀ s ≤ t, blind π s ≠ i := by
    intro t ht
    rw [mem_range] at ht
    refine mem_filter.mpr ⟨mem_range.mpr (ht.trans_le hN), fun s hs h => hi ?_⟩
    exact mem_image.mpr ⟨s, mem_range.mpr (hs.trans_lt ht), h⟩
  have := card_le_card this
  rw [card_range] at this
  exact_mod_cast this

/-- N2'. Against the Bayes-adaptive comparison: a rule that is a function of the observations only (optimism over the
prior's support is one) can be given a prior with FULL support under which it loses `d Δ - δ` more than the trivial
policy `always play i`, hence also more than the Bayes-adaptive optimum. -/
theorem prior_blind_loses (hd : 0 < d) (π : List ℝ → Fin (d + 1)) (N : ℕ) (hN : d ≤ N) (δ : ℝ) (hδ : 0 < δ) :
    ∃ (p : Fin (d + 1) → ℝ) (i : Fin (d + 1)), (∀ j, 0 < p j) ∧ ∑ j, p j = 1 ∧
      (d : ℝ) - δ ≤ ∑ j, p j * regret π j N - ∑ j, p j * regret (fun _ => i) j N := by
  obtain ⟨i, hi⟩ := worst_case_regret_ge π N hN
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hNr : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  let ρ : ℝ := min (1 / 2) (δ / (N + d))
  have hρ : 0 < ρ := lt_min (by norm_num) (by positivity)
  have hρ1 : ρ ≤ 1 / 2 := min_le_left _ _
  have hρ2 : ρ * (N + d) ≤ δ := by
    have : ρ ≤ δ / (N + d) := min_le_right _ _
    rwa [le_div_iff₀ (by positivity)] at this
  let p : Fin (d + 1) → ℝ := fun j => if j = i then 1 - ρ else ρ / d
  have hsplit : ∀ f : Fin (d + 1) → ℝ, ∑ j, p j * f j = (1 - ρ) * f i + ∑ j ∈ univ.erase i, ρ / d * f j := by
    intro f
    rw [← add_sum_erase _ _ (mem_univ i)]
    refine congrArg₂ _ (by simp [p]) (sum_congr rfl fun j hj => ?_)
    simp [p, (mem_erase.mp hj).1]
  have hcard : ((univ.erase i).card : ℝ) = d := by simp
  have hnn : ∀ (π' : List ℝ → Fin (d + 1)) j, 0 ≤ regret π' j N := fun π' j => sum_nonneg fun _ _ => gap_nonneg _ _
  refine ⟨p, i, fun j => ?_, ?_, ?_⟩
  · simp only [p]; split_ifs
    · linarith
    · positivity
  · have := hsplit fun _ => 1
    simp only [mul_one, sum_const, nsmul_eq_mul, hcard] at this
    rw [this]; field_simp; ring
  · rw [hsplit, hsplit]
    have h1 : regret (fun _ => i) i N = 0 := by simp [regret]
    have h2 : ∑ j ∈ univ.erase i, ρ / d * regret (fun _ => i) j N ≤ ρ * N := by
      calc _ ≤ ∑ _j ∈ univ.erase i, ρ / d * (N : ℝ) := by
            refine sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (by positivity)
            calc regret (fun _ => i) j N ≤ ∑ _t ∈ range N, (1 : ℝ) := by
                  refine sum_le_sum fun t _ => ?_
                  have : (0 : ℝ) < 1 / ((d : ℝ) + 1) := by positivity
                  simp only [rew]; split_ifs <;> simp_all
              _ = N := by simp
        _ = ρ * N := by rw [sum_const, nsmul_eq_mul, hcard]; field_simp
    have h3 : 0 ≤ ∑ j ∈ univ.erase i, ρ / d * regret π j N :=
      sum_nonneg fun j _ => mul_nonneg (by positivity) (hnn π j)
    rw [h1]
    nlinarith

/-- N3. Conversely `d + 1` needles cannot be represented in fewer than `d` dimensions, whatever the features.
With `d + 1 = A^H` action sequences (a combination lock) the return-linear dimension is `A^H - 1`. -/
theorem needles_need_dim {W : Type*} [AddCommGroup W] [Module ℝ W] [FiniteDimensional ℝ W] (a b : ℝ)
    (hab : a ≠ b) (φ : Fin (d + 1) → W) (ψ : Fin (d + 1) → W →ₗ[ℝ] ℝ)
    (h : ∀ i j, ψ i (φ j) = if j = i then a else b) : d ≤ Module.finrank ℝ W := by
  have hli : LinearIndependent ℝ fun j : Fin d => φ j.castSucc := by
    rw [Fintype.linearIndependent_iff]
    intro c hc k
    have h1 := congrArg (ψ k.castSucc) hc
    have h2 := congrArg (ψ (Fin.last d)) hc
    simp only [map_sum, map_smul, smul_eq_mul, map_zero, h, Fin.castSucc_inj] at h1 h2
    have hl : ∀ j : Fin d, j.castSucc ≠ Fin.last d := fun j => (Fin.castSucc_lt_last j).ne
    simp only [hl, ite_false] at h2
    have h3 : ∑ x, c x * ((if x = k then a else b) - b) = 0 := by
      simp only [mul_sub, sum_sub_distrib]; rw [h1, h2, sub_zero]
    rw [Finset.sum_eq_single k] at h3
    · simpa [sub_ne_zero.mpr hab] using h3
    · intro j _ hj; simp [hj]
    · simp
  simpa using hli.fintype_card_le_finrank

end NeonNeedle

#print axioms NeonNeedle.finrank_V
#print axioms NeonNeedle.is_linear
#print axioms NeonNeedle.bayes_regret_ge
#print axioms NeonNeedle.bayes_regret_ge_randomized
#print axioms NeonNeedle.worst_case_regret_ge
#print axioms NeonNeedle.prior_blind_loses
#print axioms NeonNeedle.needles_need_dim
