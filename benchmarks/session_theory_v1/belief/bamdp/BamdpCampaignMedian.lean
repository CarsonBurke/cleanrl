import BamdpCampaignLoss

/-!
# Campaigns that stop early are enough

`campaign_median`: the bound `4 ρ` of `campaign_ratio` for a library that need hold only replays with a budget just above a median of what `σ` still loses. These stop in up to about half of the cases.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Check
section Campaign
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]
variable {μ : Measure Ω} [IsFiniteMeasure μ] {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞} {σ : List (I × O) → I} {N : ℕ}
variable {i0 : I} {P : List (I × O) → Campaign I O} {ρ : ℝ≥0∞} {Lib : Set (Campaign I O)}

/-- After every history: below each budget that `σ` keeps in more than half of the cases there is another such budget whose replay is in the library. One budget per history, just above
the median, is enough when losses take finitely many values. -/
def Enough (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (σ : List (I × O) → I) (N : ℕ) (Lib : Set (Campaign I O)) : Prop :=
  ∀ G, G.length < N → ∀ a ≠ ⊤, μ {ω | fits y ω G} < 2 * ∫⁻ ω in {ω | fits y ω G}, (if spent y f σ ω N < a then 1 else 0) ∂μ →
    ∃ c ≤ a, μ {ω | fits y ω G} < 2 * ∫⁻ ω in {ω | fits y ω G}, (if spent y f σ ω N < c then 1 else 0) ∂μ ∧ replay y f σ c ∈ Lib

/-- At the start of a campaign, from the bound along it. -/
lemma at_start' (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : Enough μ y f σ N Lib) (hP : Greedy μ y f N Lib ρ P) {n : ℕ} {G : List (I × O)} (hn : G.length + n = N) {R : ℝ≥0∞}
    (hR0 : n = 0 → R = 0) (hRv : μ {ω | fits y ω G} = 0 → R = 0)
    (hR : ∀ c, R + 2 * ρ * c * lasts μ y (P G) n G ≤ cost μ y f (P G) n G + ρ * level μ y (spent y f σ · N) c G) (c : ℝ≥0∞) :
    R ≤ ρ * level μ y (spent y f σ · N) c G := by
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · rw [hR0 h0]; exact zero_le
  by_cases hv : μ {ω | fits y ω G} = 0
  · rw [hRv hv]; exact zero_le
  have hN : G.length < N := by omega
  have hnn : N - G.length = n := by omega
  have hφ := hP.ends G hN hv
  have hbest := hP.best G hN
  rw [hnn] at hφ hbest
  have hC : cost μ y f (P G) n G ≠ ⊤ := ((cost_le hy hB (P G) n G).trans_lt (ENNReal.mul_lt_top (ENNReal.natCast_lt_top n)
    (ENNReal.mul_lt_top hBt.lt_top (measure_lt_top _ _)))).ne
  have hφt : lasts μ y (P G) n G ≠ ⊤ := ((lasts_le hy (P G) n G).trans_lt (measure_lt_top _ _)).ne
  have hρ0 : ρ ≠ 0 := fun h => by rw [h] at hρ; simp at hρ
  set φ := lasts μ y (P G) n G
  set C := cost μ y f (P G) n G
  set v := μ {ω | fits y ω G}
  set a := C / (2 * ρ * φ) with ha
  have hd0 : 2 * ρ * φ ≠ 0 := mul_ne_zero (mul_ne_zero two_ne_zero hρ0) hφ
  have hdt : 2 * ρ * φ ≠ ⊤ := ENNReal.mul_ne_top (ENNReal.mul_ne_top ENNReal.ofNat_ne_top hρt) hφt
  have hat : a ≠ ⊤ := ENNReal.div_ne_top hC hd0
  have haC : 2 * ρ * φ * a = C := ENNReal.mul_div_cancel hd0 hdt
  have hbig : ∀ c, a ≤ c → R ≤ ρ * level μ y (spent y f σ · N) c G := by
    intro c hc
    refine ENNReal.le_of_add_le_add_right hC ?_
    calc R + C ≤ R + 2 * ρ * c * φ := by
          rw [← haC, show 2 * ρ * c * φ = 2 * ρ * φ * c by ring]; gcongr
      _ ≤ _ := hR c
      _ = _ := add_comm _ _
  rcases le_or_gt a c with h1 | h1
  · exact hbig c h1
  refine (hbig a le_rfl).trans (mul_le_mul_right (level_down (spent_meas hy hfm σ N) h1.ne_top h1.le G ?_) ρ)
  have ha0 : a ≠ 0 := (zero_le.trans_lt h1).ne'
  by_contra h9
  obtain ⟨c', hc', h6, hLc⟩ := hLib G hN a hat (not_le.1 h9)
  have h2 : cost μ y f (replay y f σ c') n G ≤ c' * v := (replay_cost hy hfm hf c' n G hn).trans ((lintegral_mono fun ω => tsub_le_self).trans (by simp [v]))
  have h3 := replay_lasts (σ := σ) (μ := μ) hy hf c' n G hn
  set m := ∫⁻ ω in {ω | fits y ω G}, (if spent y f σ ω N < c' then 1 else 0) ∂μ
  have h4 := hbest _ hLc
  have h5 : (ρ * φ * a) * (2 * m) ≤ (ρ * φ * a) * v := by
    calc _ = C * m := by rw [← haC]; ring
      _ ≤ C * lasts μ y (replay y f σ c') n G := by gcongr
      _ ≤ _ := h4
      _ ≤ ρ * (a * v * φ) := by gcongr; exact h2.trans (by gcongr)
      _ = _ := by ring
  exact absurd ((ENNReal.mul_le_mul_iff_right (mul_ne_zero (mul_ne_zero hρ0 hφ) ha0) (ENNReal.mul_ne_top (ENNReal.mul_ne_top hρt hφt) hat)).1 h5) (not_le.2 h6)

/-- Along the play of the greedy agent. -/
lemma along' (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : Enough μ y f σ N Lib) (hP : Greedy μ y f N Lib ρ P) : ∀ n G, G.length + n = N → ∀ c,
    risk μ y f (fun H i => if i = runs i0 P H then 1 else 0) n G + 2 * ρ * c * lasts μ y (inForce P G) n G ≤
      cost μ y f (inForce P G) n G + ρ * level μ y (spent y f σ · N) c G
  | 0, G, _, c => by
    rw [risk, cost, lasts, level, zero_add, zero_add, mul_add]
    refine le_trans (le_of_eq ?_) le_self_add; ring
  | n + 1, G, hn, c => by
    obtain ⟨i, hi⟩ := Option.ne_none_iff_exists'.1 (inForce_some hP.starts G)
    have hr : runs i0 P G = i := by rw [runs, hi]; rfl
    have hstep : ∀ o, risk μ y f (fun H i => if i = runs i0 P H then 1 else 0) n ((i, o) :: G) + 2 * ρ * c * lasts μ y (inForce P G) n ((i, o) :: G) ≤
        cost μ y f (inForce P G) n ((i, o) :: G) + ρ * level μ y (spent y f σ · N) c ((i, o) :: G) := by
      intro o
      have hl : ((i, o) :: G).length + n = N := by simp; omega
      have ih := along' hy hfm hf hBt hB hρ hρt hLib hP n ((i, o) :: G) hl
      by_cases h1 : inForce P G ((i, o) :: G) = none
      · rw [show inForce P ((i, o) :: G) = P ((i, o) :: G) by rw [inForce, ite_eq_left h1]] at ih
        have h2 := at_start' hy hfm hf hBt hB hρ hρt hLib hP hl (fun h => by subst h; rfl) (fun h => risk_null _ _ _ h) ih c
        cases n with
        | zero =>
          rw [risk, cost, lasts, level, zero_add, zero_add, mul_add]
          refine le_trans (le_of_eq ?_) le_self_add; ring
        | succ n =>
          rw [show lasts μ y (inForce P G) (n + 1) ((i, o) :: G) = 0 by rw [lasts, h1], mul_zero, add_zero]
          exact h2.trans le_add_self
      · rw [show inForce P ((i, o) :: G) = inForce P G by rw [inForce, ite_eq_right h1]] at ih
        exact ih c
    have h1 : risk μ y f (fun H i => if i = runs i0 P H then 1 else 0) (n + 1) G =
        ∫⁻ ω in {ω | fits y ω G}, f i (tries i G) ω ∂μ + ∑' o, risk μ y f (fun H i => if i = runs i0 P H then 1 else 0) n ((i, o) :: G) := by
      rw [risk, Finset.sum_eq_single i (fun j _ hj => by rw [hr, ite_eq_right hj, zero_mul]) (by simp), hr, ite_eq_left rfl, one_mul]
    rw [h1, cost, lasts, hi]
    dsimp only
    rw [← ENNReal.tsum_mul_left, ← level_split hy _ c G i, ← ENNReal.tsum_mul_left, add_assoc, add_assoc,
      ← CompleteLattice.summable.tsum_add CompleteLattice.summable, ← CompleteLattice.summable.tsum_add CompleteLattice.summable]
    exact add_le_add le_rfl (tsum_le_tsum hstep)

/-- `campaign_ratio` with a library that need hold only replays whose budget is just above a median of what `σ` still loses, so campaigns that stop in up to about half the cases. -/
theorem campaign_median (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : Enough μ y f σ N Lib) (hP : Greedy μ y f N Lib ρ P) (i0 : I) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f (runs i0 P) ω t ∂μ ≤ 4 * ρ * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f σ ω t ∂μ := by
  rw [← risk_eq hy hfm]
  have h := at_start' hy hfm hf hBt hB hρ hρt hLib hP (n := N) (G := []) (by simp) (fun h => by subst h; rfl) (fun h => risk_null _ _ _ h)
    (along' (i0 := i0) hy hfm hf hBt hB hρ hρt hLib hP N [] (by simp)) 0
  refine h.trans (le_of_eq ?_)
  simp [level, fits, spent]; ring


end Campaign
end Check
end Practice
end Bamdp
#print axioms Bamdp.Practice.Check.campaign_median
