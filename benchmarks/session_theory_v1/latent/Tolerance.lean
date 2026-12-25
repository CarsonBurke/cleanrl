import OneLife
import MisspecifiedLinear

/-!
# How many surprises, when the best hypothesis is only approximately right?

1. With one feature and equal thresholds, surprises can go on for as long as you like.
2. With threshold `ω = ε √a`, `a` of order `k log`, there are fewer than about `a + 1` of them.
-/

open Finset Matrix

namespace OneLife

/-- One bounded feature `x`, one bounded parameter `θ`, error `θ x`, truth `θ = 0`. For ANY `ε > 0` and ANY length `K` there
are `K` trials, each contradicting a parameter that fitted all the earlier ones within the same `ε`. -/
theorem equal_thresholds_never_end (ε : ℝ) (hε : 0 < ε) (K : ℕ) :
    ∃ x θ : ℕ → ℝ, (∀ i < K, |x i| ≤ 1 ∧ |θ i| ≤ 4 * ε) ∧ ∀ i < K, ε < |θ i * x i| ∧ ∀ j < i, |θ i * x j| ≤ ε := by
  rcases Nat.eq_zero_or_pos K with rfl | hK
  · exact ⟨0, 0, by simp, by simp⟩
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  let x : ℕ → ℝ := fun i => 1 / 2 + (i + 1) / (2 * K)
  let y : ℕ → ℝ := fun i => 1 / 2 + (i + 1 / 2) / (2 * K)
  have hy : ∀ i, 1 / 2 < y i := fun i => by
    have : (0 : ℝ) < (i + 1 / 2) / (2 * K) := by positivity
    simp only [y]; linarith
  have hx : ∀ i, 0 < x i := fun i => by simp only [x]; positivity
  have hθ : ∀ i, 0 < ε / y i := fun i => div_pos hε (by linarith [hy i])
  refine ⟨x, fun i => ε / y i, fun i hi => ⟨?_, ?_⟩, fun i _ => ⟨?_, fun j hj => ?_⟩⟩
  · rw [abs_of_pos (hx i)]
    have : ((i : ℝ) + 1) / (2 * K) ≤ 1 / 2 := by
      rw [div_le_iff₀ (by positivity)]
      have : ((i : ℝ) + 1) ≤ K := by exact_mod_cast hi
      linarith
    simp only [x]; linarith
  · rw [abs_of_pos (hθ i), div_le_iff₀ (by linarith [hy i])]; nlinarith [hy i]
  · rw [abs_of_pos (mul_pos (hθ i) (hx i)), div_mul_eq_mul_div, lt_div_iff₀ (by linarith [hy i])]
    refine mul_lt_mul_of_pos_left ?_ hε
    have : ((i : ℝ) + 1 / 2) / (2 * K) < (i + 1) / (2 * K) := by gcongr; norm_num
    simp only [x, y]; linarith
  · rw [abs_of_pos (mul_pos (hθ i) (hx j)), div_mul_eq_mul_div, div_le_iff₀ (by linarith [hy i])]
    refine mul_le_mul_of_nonneg_left ?_ hε.le
    have : ((j : ℝ) + 1) / (2 * K) ≤ (i + 1 / 2) / (2 * K) := by
      have : (j : ℝ) + 1 ≤ i := by exact_mod_cast hj
      exact div_le_div_of_nonneg_right (by linarith) (by positivity)
    simp only [x, y]; linarith

variable {W H A ι : Type*} [Fintype A] [Nonempty A] {ρ : ι → ℝ} {q : ι → H → A → ℝ} {rew : W → H → A → ℝ}
  {nxt : W → H → A → H} {ε ω S M : ℝ} {w : W}

theorem surprising_drop : ∀ (D : List (Exp H A)) (m : ℕ), Surprising ρ q rew nxt ε ω w D →
    Surprising ρ q rew nxt ε ω w (D.drop m)
  | [], m, h => by simpa using h
  | _ :: _, 0, h => h
  | _ :: D, m + 1, h => surprising_drop D m h.1

theorem surprising_get : ∀ (D : List (Exp H A)), Surprising ρ q rew nxt ε ω w D → ∀ k : Fin D.length,
    (∃ h a, D.get k = exper rew nxt w h a) ∧
      ∃ i, ω < |err ρ q i (D.get k)| ∧ ∀ j : Fin D.length, k < j → |err ρ q i (D.get j)| ≤ ε
  | [], _, k => k.elim0
  | x :: D, ⟨hD, hx, i, hf, hv⟩, k => by
    refine Fin.cases ⟨hx, i, hv, fun j => ?_⟩ (fun k => ?_) k
    · refine Fin.cases (fun h => absurd h (lt_irrefl _)) (fun j _ => hf _ (List.get_mem D j)) j
    · obtain ⟨h1, i, h2, h3⟩ := surprising_get D hD k
      refine ⟨h1, i, h2, fun j => ?_⟩
      exact Fin.cases (fun h => absurd h (Fin.not_lt_zero _)) (fun j h => h3 j (Fin.succ_lt_succ_iff.mp h)) j

/-- Errors linear in `k` bounded features, fit only up to `ε`: fewer than `K` surprises above `ω`, as soon as `K` satisfies
`k log (1 + K B² L² / (k ε²)) < a log (1 + K / (a + 1))` with `a = ω² / ε²`. -/
theorem surpriseDim_tolerant {k : ℕ} (hk : 0 < k) (ψ : Exp H A → Fin k → ℝ) (θ : ι → Fin k → ℝ) {B L : ℝ}
    (hB : 0 < B) (hL : 0 ≤ L) (hε : 0 < ε) (hω : 0 < ω)
    (hlin : ∀ i h a, err ρ q i (exper rew nxt w h a) = θ i ⬝ᵥ ψ (exper rew nxt w h a))
    (hψ : ∀ h a, ψ (exper rew nxt w h a) ⬝ᵥ ψ (exper rew nxt w h a) ≤ L ^ 2) (hθ : ∀ i, θ i ⬝ᵥ θ i ≤ B ^ 2) (K : ℕ)
    (hK : (k : ℝ) * Real.log (1 + K * (B / 2) ^ 2 * L ^ 2 / (k * (ε / 2) ^ 2)) <
      ω ^ 2 / (4 * (ε / 2) ^ 2) * Real.log (1 + K / (ω ^ 2 / (4 * (ε / 2) ^ 2) + 1))) :
    SurpriseDim ρ q rew nxt ε ω w K := by
  intro D₀ hD₀
  by_contra hlt
  push Not at hlt
  set D := D₀.drop (D₀.length - K) with hDdef
  have hD : Surprising ρ q rew nxt ε ω w D := surprising_drop _ _ hD₀
  have hlen : D.length = K := by rw [hDdef, List.length_drop]; omega
  have g := surprising_get D hD
  choose h1 i h2 h3 using g
  have hl : ∀ (j : ι) (m : Fin D.length), err ρ q j (D.get m) = θ j ⬝ᵥ ψ (D.get m) := fun j m => by
    obtain ⟨h, a, e⟩ := h1 m; rw [e]; exact hlin j h a
  -- oldest first, with the sign chosen so that the error is positive
  let u : Fin D.length → Fin k → ℝ := fun m => ψ (D.get m.rev)
  let sg : Fin D.length → ℝ := fun m => if 0 ≤ θ (i m.rev) ⬝ᵥ ψ (D.get m.rev) then 1 else -1
  have hsg : ∀ m, sg m = 1 ∨ sg m = -1 := fun m => by simp only [sg]; split_ifs <;> simp
  have := RobustBandit.subsequence_telescoping_bound hk u (fun m => sg m • θ (i m.rev)) (B / 2) L (ε / 2) ω
    (by positivity) hL (by positivity) hω
    (fun m => by obtain ⟨h, a, e⟩ := h1 m.rev; simp only [u]; rw [e]; exact hψ h a)
    (fun m => by
      have := hθ (i m.rev)
      rcases hsg m with e | e <;> simp only [e, smul_dotProduct, dotProduct_smul, smul_eq_mul] <;> linarith)
    (fun j m hjm => by
      have := h3 m.rev j.rev (Fin.rev_lt_rev.mpr hjm)
      rw [hl] at this
      rcases hsg m with e | e <;> simp only [e, smul_dotProduct, smul_eq_mul, u, one_mul, neg_one_mul, abs_neg] <;> linarith)
    (fun m => by
      have := h2 m.rev
      rw [hl] at this
      simp only [smul_dotProduct, smul_eq_mul, sg, u]
      split_ifs with hs
      · rw [abs_of_nonneg hs] at this; linarith
      · rw [abs_of_neg (not_le.mp hs)] at this; linarith)
  simp only [hlen] at this
  linarith

/-- MAIN, usable form. One life, no resets, approximately correct hypotheses, errors linear in `k` features. The loss against
every history-dependent policy, hence against the Bayes-adaptive optimum, is at most `n (ε + ω) + K (S + M) + 2 S`,
where `K` solves the logarithmic inequality above and depends on neither `n` nor the number of states. -/
theorem near_bayes_optimal_tolerant [Fintype W] [Fintype ι] [Nonempty ι] {k : ℕ} (hk : 0 < k) (t : W → ι)
    (ht : ∀ w, Describes ρ q rew nxt ε (t w) w) (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S)
    (hM : ∀ w h a, ρ (t w) - rew w h a ≤ M) (hC : 0 ≤ S + M)
    (ψ : Exp H A → Fin k → ℝ) (θ : W → ι → Fin k → ℝ) {B L : ℝ} (hB : 0 < B) (hL : 0 ≤ L) (hε : 0 < ε) (hω : 0 < ω)
    (hlin : ∀ w i h a, err ρ q i (exper rew nxt w h a) = θ w i ⬝ᵥ ψ (exper rew nxt w h a))
    (hψ : ∀ w h a, ψ (exper rew nxt w h a) ⬝ᵥ ψ (exper rew nxt w h a) ≤ L ^ 2) (hθ : ∀ w i, θ w i ⬝ᵥ θ w i ≤ B ^ 2) (K : ℕ)
    (hK : (k : ℝ) * Real.log (1 + K * (B / 2) ^ 2 * L ^ 2 / (k * (ε / 2) ^ 2)) <
      ω ^ 2 / (4 * (ε / 2) ^ 2) * Real.log (1 + K / (ω ^ 2 / (4 * (ε / 2) ^ 2) + 1)))
    (p : W → ℝ) (hp : ∀ w, 0 ≤ p w) (h1 : ∑ w, p w = 1) (π : List (Exp H A) → H → A) (n : ℕ) (h : H) :
    ∑ w, p w * life rew nxt w π n [] h - ∑ w, p w * life rew nxt w (agent ρ q ε ω) n [] h ≤
      n * (ε + ω) + K * (S + M) + 2 * S :=
  near_bayes_optimal t ht hS hM hC hω.le
    (fun w => surpriseDim_tolerant hk ψ (θ w) hB hL hε hω (hlin w) (hψ w) (hθ w) K hK) p hp h1 π n h

end OneLife
#print axioms OneLife.equal_thresholds_never_end
#print axioms OneLife.surpriseDim_tolerant
#print axioms OneLife.near_bayes_optimal_tolerant
