import BamdpPracticeRough

/-!
# `rough_const`: an instance, and why its floor term is needed

`rough_instance`: three uncertain skills that meet every hypothesis with `ρ = 1`.
`floor_needed`: an agent that meets `Commits` falls short by `N (ρ - 1) F` where the best agent falls short by 0. So the term `(ρ - 1) F` per episode is real; only its constant may improve.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
namespace Bamdp
namespace Practice
namespace Floor

/-! ### The term `(ρ - 1) F` of `rough_const` is there -/

/-- `true` always loses `ρ F`, `false` always loses `F`. -/
noncomputable def two {ρ F : ℝ} (hρ : 1 ≤ ρ) (hF : 0 ≤ F) (i : Bool) : Skill Unit Unit (ρ * F) :=
  course (ρ * F) (fun _ => if i then ρ * F else F) fun _ => by split_ifs <;> constructor <;> nlinarith [mul_nonneg (by linarith : (0:ℝ) ≤ ρ) hF]

variable {ρ F β : ℝ} (hρ : 1 ≤ ρ) (hF : 0 ≤ F)

lemma two_floor (ω : Bool → Unit) : floor (two hρ hF) ω = F := by
  have h : ∀ p : Bool × ℕ, F ≤ loses (two hρ hF) p.1 p.2 ω := fun p => by
    change F ≤ if p.1 then ρ * F else F
    split_ifs <;> nlinarith
  exact le_antisymm (ciInf_le ⟨F, by rintro _ ⟨p, rfl⟩; exact h p⟩ (false, 0)) (le_ciInf h)

lemma two_short (i : Bool) (N : ℕ) : shortfall (two hρ hF) (fun _ => i) N = N * ((if i then ρ * F else F) - F) := by
  have h1 : ∀ t, lossAt (two hρ hF) (fun _ => i) t = if i then ρ * F else F := by
    intro t
    have : ∀ ω, paid (shows (two hρ hF)) (loses (two hρ hF)) (fun _ => i) ω t = if i then ρ * F else F := fun _ => rfl
    rw [lossAt]; simp_rw [this]; simp
  rw [shortfall]; simp_rw [h1, two_floor]; simp; split_ifs <;> ring

/-- Two known skills that lose `F` and `ρ F` at every practice, for ever. An agent whose prices are right up to the factor `ρ` and that finishes what it starts may stay with the worse one:
it falls short by `N (ρ - 1) F`, where the best agent falls short by nothing. So no factor on the shortfall of others can replace the term. -/
theorem floor_needed (N : ℕ) (h0 : 0 ≤ β) (h1 : β < 1) : Harm (two hρ hF) 1 0 ∧ (∃ pl y, Commits (two hρ hF) β ρ 0 0 pl y ∧
    shortfall (two hρ hF) (fun H => (pl H).skill) N = N * ((ρ - 1) * F)) ∧ shortfall (two hρ hF) (fun _ => false) N = 0 ∧ ∫ ω, floor (two hρ hF) ω ∂prior (two hρ hF) = F := by
  have hB : 0 ≤ ρ * F := mul_nonneg (by linarith) hF
  refine ⟨harm_mono fun i k e => le_rfl, ⟨fun _ => ⟨true, fun _ _ => False, 0⟩, fun _ => ρ * F, ?_, ?_⟩, ?_, ?_⟩
  · have hf : ∀ H, Fresh (two hρ hF) β ρ 0 ⟨true, fun _ _ => False, 0⟩ (ρ * F) H := by
      intro H
      refine ⟨hB, ?_, ?_⟩
      · have h2 : ∀ (f : ℕ → Unit → ℝ) h, (two hρ hF true).stretch β f (fun _ _ => False) 1 h = f h.length () := by
          intro f h; rw [Skill.stretch, two, course_avg]; simp [Skill.stretch]
        rw [worth]; dsimp only
        rw [zero_add, h2, h2]; simp [two, course]
      · have : F ≤ minPrice (two hρ hF) β H := le_ciInf fun i => course_price_ge h0 h1 hB (by nlinarith) fun k _ => by split_ifs <;> nlinarith
        have := mul_le_mul_of_nonneg_left this (by linarith : (0:ℝ) ≤ ρ); linarith
    exact ⟨hf _, fun H o => Or.inr ⟨hf _, by simp [owed]⟩⟩
  · rw [two_short]; simp; ring_nf; simp
  · rw [two_short]; simp
  · simp_rw [two_floor]; simp

/-! ### Three uncertain skills that meet the hypotheses of `rough_const` -/

/-- Quick to learn (one practice) or slow (four), a fair coin. A practice shows whether the skill is mastered. It loses 1 before that and 1/4 after. -/
noncomputable def learn : Skill Bool Bool 1 where
  law := (1 / 2 : ℝ≥0∞) • Measure.dirac true + (1 / 2 : ℝ≥0∞) • Measure.dirac false
  prob := ⟨by simp [ENNReal.inv_two_add_inv_two]⟩
  out k e := decide ((if e then 1 else 4) ≤ k + 1)
  loss k e := if k < (if e then 1 else 4) then 1 else 1 / 4
  out_meas _ := measurable_of_countable _
  loss_meas _ := measurable_of_countable _
  loss_nonneg k e := by split_ifs <;> norm_num
  loss_le k e := by split_ifs <;> norm_num

theorem rough_instance {N : ℕ} (hN : 0 < N) {ε : ℝ} (hε : 0 < ε) : ∃ pl y, Commits (fun _ : Fin 3 => learn) (N / (N + 1)) 1 ε 0 pl y ∧
    ∀ σ : List (Fin 3 × Bool) → Fin 3, shortfall (fun _ : Fin 3 => learn) (fun H => (pl H).skill) N ≤
      ((1 + 1 / (N : ℝ)) ^ (N - 1) + 1) * shortfall (fun _ : Fin 3 => learn) σ N + (1 + 1 / (N : ℝ)) ^ (N - 1) * (N + 1) * ε := by
  obtain ⟨h0, h1, -⟩ := life_discount hN
  obtain ⟨pl, y, h⟩ := commits_exists (A := fun _ : Fin 3 => learn) h0 h1 zero_le_one hε
  refine ⟨pl, y, h, fun σ => ?_⟩
  have hA : Harm (fun _ : Fin 3 => learn) 1 0 := harm_mono fun i k e => by
    simp only [learn]; cases e <;> simp <;> split_ifs <;> first | omega | norm_num
  simpa using rough_const zero_le_one zero_le_one hA hN le_rfl hε.le le_rfl h σ
end Floor
end Practice
end Bamdp
#print axioms Bamdp.Practice.Floor.floor_needed
#print axioms Bamdp.Practice.Floor.rough_instance
