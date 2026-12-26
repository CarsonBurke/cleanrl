import BamdpFinds
open Finset Matrix MeasureTheory ProbabilityTheory
open Bamdp.Gaussian Bamdp.LifeList Bamdp.Plans
attribute [local instance 10] Classical.propDecidable
namespace Bamdp
namespace Finds
/-- `other` is the same as one bound for all episodes: the best single find. -/
theorem other_static {k 𝒳 : Type*} [Fintype k] [Nonempty 𝒳] {f : 𝒳 → k → ℝ} {θ : k → ℝ} {p : ℝ} (hp : ∀ x, f x ⬝ᵥ θ ≤ p) {r : ℕ → ℝ} {N : ℕ}
    (other : ∀ t < N, ∃ x, r t ≤ f x ⬝ᵥ θ) : ∑ t ∈ range N, r t ≤ N * ⨆ x, f x ⬝ᵥ θ := by
  have hb : BddAbove (Set.range fun x => f x ⬝ᵥ θ) := ⟨p, by rintro _ ⟨x, rfl⟩; exact hp x⟩
  calc _ ≤ ∑ t ∈ range N, ⨆ x, f x ⬝ᵥ θ := sum_le_sum fun t ht => by
        obtain ⟨x, hx⟩ := other t (mem_range.1 ht); exact hx.trans (le_ciSup hb x)
    _ = _ := by simp
variable {A : Type*} [Fintype A]
/-- The conclusion of `hidden_found`, with a choice that is told the good want and looks at nothing. -/
theorem hidden_told [Nonempty A] (M : ℕ) (good : A) {v ε : ℝ} (hv : 0 < v) (hε : 0 < ε) (N : ℕ) :
    ∃ w : ℕ → Option {x : List A × A // x.1.length ≤ M}, Life (fun x => mark M x.1) (fun _ x => x.1.1.length) v 1 1 0 (fun _ _ _ => ⟨(List.replicate M good, good), by simp⟩) w (fun t => (w t).elim 0 fun x => hidden M good x.1.1 x.1.2) ∧
      (N : ℝ) ≤ ∑ t ∈ range N, (w t).elim 0 (fun x => hidden M good x.1.1 x.1.2) + 2 * √(N * (Real.exp 1 * ((v + 1) * lessons A v N))) + (M + ε) * (lessons A v N + 1) := by
  let x0 : {x : List A × A // x.1.length ≤ M} := ⟨(List.replicate M good, good), by simp⟩
  obtain ⟨w, life⟩ := life_exists (v := v) (ℓ := 1) (P0 := 1) (S0 := 0) (fun x : {x : List A × A // x.1.length ≤ M} => mark M x.1) (B := fun _ _ x => x.1.1.length) (fun _ _ _ _ => rfl) hv PosDef.one (fun _ _ _ _ => x0) fun _ o => o.elim 0 fun x => hidden M good x.1.1 x.1.2
  refine ⟨w, life, ?_⟩
  set φ := fun t => shows (fun x : {x : List A × A // x.1.length ≤ M} => mark M x.1) (w t)
  have hsq : ∀ t, φ t ⬝ᵥ φ t ≤ 1 := fun t => shows_sq zero_le_one (fun x => by unfold mark; split_ifs <;> simp) (w t)
  have g1 : hidden M good x0.1.1 x0.1.2 = 1 := by simp [hidden, x0]
  have cost := phases (N := N) (φ := φ) (ℓ := 1) (P0 := 1) (Λ := 1) (C := (M : ℝ) + ε) (a := fun t => 1 - (w t).elim 0 fun x => hidden M good x.1.1 x.1.2) hv PosDef.one one_pos zero_le_one hsq (by positivity) fun s hs => ?_
  · rw [room_one hv, div_one, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, mul_one] at cost
    linarith [Real.sqrt_nonneg (N * (Real.exp 1 * ((v + 1) * lessons A v N)))]
  · calc _ ≤ ∑ t ∈ range N with fresh v 1 1 φ t = s, (if t < s + M then (1 : ℝ) else 0) := sum_le_sum fun t ht => by
          have e := (mem_filter.1 ht).2
          have h := life t
          have hs := fresh_le (ℓ := 1) (φ := φ) hv PosDef.one t
          simp only [] at h
          change w t = if x0.1.1.length ≤ t - fresh v 1 1 φ t then some x0 else none at h
          rw [show x0.1.1.length = M by simp [x0], e] at h
          rw [e] at hs
          by_cases hc : t < s + M
          · rw [ite_eq_left hc]
            have : (0 : ℝ) ≤ (w t).elim 0 fun x => hidden M good x.1.1 x.1.2 := by
              cases w t with
              | none => simp
              | some x => simp only [Option.elim]; unfold hidden; split_ifs <;> norm_num
            linarith
          · rw [ite_eq_right hc, h, ite_eq_left (by omega)]
            simp only [Option.elim, g1]; norm_num
      _ ≤ ∑ t ∈ Ico s (s + M), (1 : ℝ) := by
          rw [← sum_filter]
          refine sum_le_sum_of_subset_of_nonneg (fun t ht => ?_) fun _ _ _ => zero_le_one
          obtain ⟨a, e⟩ := mem_filter.1 ht
          exact mem_Ico.2 ⟨(mem_filter.1 a).2 ▸ fresh_le hv PosDef.one t, e⟩
      _ ≤ _ := by simp; linarith
end Finds
end Bamdp
#print axioms Bamdp.Finds.other_static
#print axioms Bamdp.Finds.hidden_told
