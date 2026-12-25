import BamdpPracticeCampaign
import BamdpPracticeRough

/-!
# Campaigns: what `Foreseen` and the library really ask

`foreseen_iff`: `Foreseen` holds exactly when the loss of practice `k` of a skill is a function of what that skill itself showed before. So skills may be tied in what practice shows later, not in the next loss.
`whole_life`: the hypothesis `hLib` of `campaign_ratio` puts a campaign into the library that never stops and loses what `σ` loses. With that library the best whole-life plan already has factor 1. `BamdpCampaignMedian` asks for less.
`campaign_mean`: a mean loss within a factor `l` and an amount `e` of a forecast from the skill's own record gives `4 ρ (l loss + N e)`.
`campaign_seen_four`: losses seen only afterwards, at most `b i`: `4 (loss + sum of b i)`. The rule charges each practice the last loss it saw.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Check

section Any
variable {Ω I O : Type*} {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞}

/-- `Foreseen` says exactly this: the loss of practice `k` of a skill is a function of what that skill itself has shown in its first `k` practices. -/
theorem foreseen_iff : Foreseen y f ↔ ∀ i k ω ω', (∀ j < k, y i j ω = y i j ω') → f i k ω = f i k ω' := by
  constructor
  · intro h i k ω ω' hj
    have h1 : ∀ (ω : Ω) t, tries i (hist y (fun _ => i) ω t) = t := by
      intro ω t; induction t with
      | zero => rfl
      | succ t ih => rw [tries_step, ih, ite_eq_left rfl]
    have h2 : ∀ t ≤ k, hist y (fun _ => i) ω t = hist y (fun _ => i) ω' t := by
      intro t; induction t with
      | zero => intro _; rfl
      | succ t ih => intro ht; rw [hist, hist, ← ih (by omega), h1, hj t (by omega)]
    have h3 := h (hist y (fun _ => i) ω k) i ω ω' (fits_hist k) (by rw [h2 k le_rfl]; exact fits_hist k)
    rwa [h1] at h3
  · intro h H i ω ω' h1 h2
    exact h i _ ω ω' fun j hj => fits_agree h1 h2 hj

/-- So the loss of the first practice is one number, the same in all worlds. -/
theorem foreseen_first (h : Foreseen y f) (i : I) (ω ω' : Ω) : f i 0 ω = f i 0 ω' := foreseen_iff.1 h i 0 ω ω' fun _ hj => absurd hj (Nat.not_lt_zero _)

variable [MeasurableSpace Ω] {μ : Measure Ω} {g : I → ℕ → Ω → ℝ≥0∞} [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

/-- And under the hypotheses of `campaign_noise` nothing that other skills show moves the mean loss of a first practice. -/
theorem noise_first (hf : Foreseen y f) (h : SameMean μ y g f) (i : I) (ω0 : Ω) (H : List (I × O)) (hH : tries i H = 0) :
    ∫⁻ ω in {ω | fits y ω H}, g i 0 ω ∂μ = f i 0 ω0 * μ {ω | fits y ω H} := by
  have := h H i; rw [hH] at this
  rw [this, ← setLIntegral_const]
  exact lintegral_congr fun ω => foreseen_first hf i ω ω0

/-! ### What a whole-life plan of the same library does -/

variable [Fintype I] {σ : List (I × O) → I} {N : ℕ}

lemma tries_hist_lt {ω : Ω} {s t : ℕ} (h : s < t) : tries (σ (hist y σ ω s)) (hist y σ ω s) < tries (σ (hist y σ ω s)) (hist y σ ω t) := by
  have := tries_mono (y := y) (σ := σ) (ω := ω) (σ (hist y σ ω s)) (show s + 1 ≤ t from h)
  dsimp only at this; rw [tries_step, ite_eq_left rfl] at this; omega

lemma fresh_self {ω : Ω} {t : ℕ} (hN : t < N) : fresh y σ (hist y σ ω t) ω = t := by
  have hl : (hist y σ ω t).length < N := by rw [hist_length]; exact hN
  obtain ⟨-, h2, h3⟩ := fresh_spec (y := y) (σ := σ) (ω := ω) hl
  refine le_antisymm (Nat.sInf_le (by change tries _ _ ≤ tries _ _; exact le_rfl)) (not_lt.1 fun h => ?_)
  exact absurd h2 (not_le.2 (tries_hist_lt h))

/-- The hypothesis `hLib` of `campaign_ratio` puts into the library, as the replay with budget `⊤`, a campaign that never stops and loses exactly what `σ` loses. -/
theorem whole_life [IsFiniteMeasure μ] (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B) :
    lasts μ y (replay y f σ ⊤) N [] = μ Set.univ ∧ cost μ y f (replay y f σ ⊤) N [] = ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f σ ω t ∂μ := by
  have key : ∀ n H, H.length + n = N → (∀ ω, fits y ω H → hist y σ ω H.length = H) → lasts μ y (replay y f σ ⊤) n H = μ {ω | fits y ω H} ∧
      cost μ y f (replay y f σ ⊤) n H = risk μ y f (fun H i => if i = σ H then 1 else 0) n H := by
    intro n
    induction n with
    | zero => intro H _ _; exact ⟨rfl, rfl⟩
    | succ n ih =>
      intro H hn hH
      have h1 : ∀ o ω, fits y ω ((σ H, o) :: H) → hist y σ ω ((σ H, o) :: H).length = (σ H, o) :: H := by
        intro o ω h; rw [List.length_cons, hist, hH ω h.1, h.2]
      have hN : H.length < N := by omega
      by_cases hex : ∃ ω, fits y ω H
      · obtain ⟨ω0, h0⟩ := hex
        have h3 : fresh y σ H ω0 = H.length := by
          have := fresh_self (y := y) (σ := σ) (ω := ω0) hN; rwa [hH ω0 h0] at this
        have h4 : replay y f σ ⊤ H = some (σ H) := by
          rw [replay_eq hf ⊤ hN h0, h3, hH ω0 h0, ite_eq_left]
          exact (ENNReal.sum_ne_top.2 fun s _ => ((hB _ _ _).trans_lt hBt.lt_top).ne).lt_top
        have h5 := fun o => ih ((σ H, o) :: H) (by simp; omega) (h1 o)
        constructor
        · rw [lasts, h4]; dsimp only
          rw [tsum_congr fun o => (h5 o).1]
          simpa using split_outcome (μ := μ) hy H (σ H) fun _ => 1
        · rw [cost, h4, risk, Finset.sum_eq_single (σ H) (fun i _ hi => by simp [hi]) (by simp), ite_eq_left rfl, one_mul]
          dsimp only
          rw [tsum_congr fun o => (h5 o).2]
      · have h2 : ∀ o ω, ¬ fits y ω ((σ H, o) :: H) := fun o ω h => hex ⟨ω, h.1⟩
        have h3 : μ {ω | fits y ω H} = 0 := by
          rw [show {ω | fits y ω H} = ∅ by ext ω; simpa using fun h => hex ⟨ω, h⟩]; simp
        have h4 : replay y f σ ⊤ H = none := by rw [replay, dite_eq_right hex]
        refine ⟨by rw [lasts, h4, h3], ?_⟩
        rw [cost, h4]; dsimp only
        exact (risk_null _ _ _ h3).symm
  obtain ⟨h1, h2⟩ := key N [] (by simp) fun _ _ => rfl
  refine ⟨h1.trans (by simp [fits]), h2.trans (risk_eq hy hfm σ N)⟩

/-! ### Means that other skills move by a bounded factor -/

lemma risk_mono {p : List (I × O) → I → ℝ≥0∞} (h : ∀ H i, ∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ ≤ ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ) :
    ∀ n H, risk μ y g p n H ≤ risk μ y f p n H
  | 0, _ => le_rfl
  | n + 1, H => by
    rw [risk, risk]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_right (add_le_add (h H i) (tsum_le_tsum fun o => risk_mono h n _)) _

lemma risk_shift (hy : ∀ i k, Measurable (y i k)) {p : List (I × O) → I → ℝ≥0∞} (hp : ∀ H, ∑ i, p H i = 1) {l e : ℝ≥0∞}
    (h : ∀ H i, ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ ≤ l * ∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ + e * μ {ω | fits y ω H}) :
    ∀ n H, risk μ y f p n H ≤ l * risk μ y g p n H + n * (e * μ {ω | fits y ω H})
  | 0, _ => by simp [risk]
  | n + 1, H => by
    rw [risk, risk]
    calc _ ≤ ∑ i, p H i * ((l * ∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ + e * μ {ω | fits y ω H}) +
          (l * ∑' o, risk μ y g p n ((i, o) :: H) + n * (e * μ {ω | fits y ω H}))) := Finset.sum_le_sum fun i _ => by
          refine mul_le_mul_right (add_le_add (h H i) ((tsum_le_tsum fun o => risk_shift hy hp h n _).trans (le_of_eq ?_))) _
          have h1 := split_outcome (μ := μ) hy H i fun _ => 1
          simp only [setLIntegral_const, one_mul] at h1
          rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, h1]
      _ = ∑ i, (l * (p H i * (∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ + ∑' o, risk μ y g p n ((i, o) :: H))) + p H i * ((n + 1) * (e * μ {ω | fits y ω H}))) :=
          Finset.sum_congr rfl fun i _ => by ring
      _ = _ := by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp, one_mul]; push_cast; rfl

variable [IsFiniteMeasure μ] {ρ : ℝ≥0∞} {Lib : Set (Campaign I O)} {P : List (I × O) → Campaign I O}

/-- A weaker hypothesis that covers `campaign_rough` and `campaign_noise`. Loss `g` may be surprising, and other skills may move its mean, as long as after every history
the mean lies between `f / l - e / l` and `f` for a forecast `f` made from the skill's own record. The rule reckons with `f`. -/
theorem campaign_mean (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hgm : ∀ i k, Measurable (g i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤)
    (hB : ∀ i k ω, f i k ω ≤ B) (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ P) (i0 : I) {l e : ℝ≥0∞}
    (h1 : ∀ H i, ∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ ≤ ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ)
    (h2 : ∀ H i, ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ ≤ l * ∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ + e * μ {ω | fits y ω H}) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g (runs i0 P) ω t ∂μ ≤ 4 * ρ * (l * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g σ ω t ∂μ + N * (e * μ Set.univ)) := by
  have h3 := campaign_ratio hy hfm hf hBt hB hρ hρt hLib hP i0
  rw [← risk_eq hy hfm, ← risk_eq hy hfm] at h3
  rw [← risk_eq hy hgm, ← risk_eq hy hgm]
  refine (risk_mono h1 N []).trans (h3.trans (mul_le_mul_right ?_ _))
  simpa [fits] using risk_shift (μ := μ) (f := f) (g := g) hy (p := fun H i => if i = σ H then 1 else 0) (fun H => by simp) h2 N []

/-! ### Losses that show only afterwards: reckon with the last one seen -/

/-- What an agent pays, sorted by skill. -/
lemma paid_by_skill (f : I → ℕ → Ω → ℝ≥0∞) (σ : List (I × O) → I) (ω : Ω) (n : ℕ) :
    ∑ t ∈ Finset.range n, paid y f σ ω t = ∑ i, ∑ k ∈ Finset.range (tries i (hist y σ ω n)), f i k ω := by
  induction n with
  | zero => simp [hist, tries]
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, ← Finset.sum_erase_add _ _ (Finset.mem_univ (σ (hist y σ ω n))), ← Finset.sum_erase_add (a := σ (hist y σ ω n)) _ _ (Finset.mem_univ _),
      add_assoc, tries_step, ite_eq_left rfl, Finset.sum_range_succ, paid]
    congr 1
    refine Finset.sum_congr rfl fun i hi => ?_
    rw [tries_step, ite_eq_right (Finset.ne_of_mem_erase hi).symm, add_zero]

/-- The forecast for a skill is its last loss, and `b i` before the first practice. -/
noncomputable def late (b : I → ℝ≥0∞) (g : I → ℕ → Ω → ℝ≥0∞) (i : I) : ℕ → Ω → ℝ≥0∞
  | 0, _ => b i
  | k + 1, ω => g i k ω

variable {b : I → ℝ≥0∞}

lemma late_le (hb : ∀ i k ω, g i k ω ≤ b i) (i : I) (n : ℕ) (ω : Ω) : ∑ k ∈ Finset.range n, g i k ω ≤ ∑ k ∈ Finset.range n, late b g i k ω := by
  cases n with
  | zero => simp
  | succ n => rw [Finset.sum_range_succ, Finset.sum_range_succ']; exact add_le_add le_rfl (hb i n ω)

lemma le_late (i : I) (n : ℕ) (ω : Ω) : ∑ k ∈ Finset.range n, late b g i k ω ≤ ∑ k ∈ Finset.range n, g i k ω + if n = 0 then 0 else b i := by
  cases n with
  | zero => simp
  | succ n =>
    rw [Finset.sum_range_succ', ite_eq_right (Nat.succ_ne_zero n)]
    exact add_le_add (Finset.sum_le_sum_of_subset (Finset.range_mono n.le_succ)) le_rfl

/-- **Without `Foreseen`.** The loss of a practice may be a surprise, and what other skills have shown may tell about it, in any way. It has to show afterwards, and be at most `b i`.
The rule that reckons with the last loss seen of each skill loses at most `4 ρ` times (what `σ` loses, plus `b i` for each skill that `σ` ever practises). -/
theorem campaign_seen (hy : ∀ i k, Measurable (y i k)) (hgm : ∀ i k, Measurable (g i k)) (hs : ∀ i k ω ω', (∀ j ≤ k, y i j ω = y i j ω') → g i k ω = g i k ω')
    (hbt : ∀ i, b i ≠ ⊤) (hb : ∀ i k ω, g i k ω ≤ b i) (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y (late b g) σ c ∈ Lib) (hP : Greedy μ y (late b g) N Lib ρ P) (i0 : I) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g (runs i0 P) ω t ∂μ ≤
      4 * ρ * ∫⁻ ω, (∑ t ∈ Finset.range N, paid y g σ ω t + ∑ i, if tries i (hist y σ ω N) = 0 then 0 else b i) ∂μ := by
  have hf : Foreseen y (late b g) := foreseen_iff.2 fun i k ω ω' h => by
    cases k with
    | zero => rfl
    | succ k => exact hs i k ω ω' fun j hj => h j (by omega)
  have hfm : ∀ i k, Measurable (late b g i k) := fun i k => by
    cases k with
    | zero => exact measurable_const
    | succ k => exact hgm i k
  have hle : ∀ i, b i ≤ ∑ i, b i := fun i => Finset.single_le_sum (fun _ _ => zero_le) (Finset.mem_univ i)
  refine (lintegral_mono fun ω => ?_).trans ((campaign_ratio (B := ∑ i, b i) hy hfm hf (ENNReal.sum_ne_top.2 fun i _ => hbt i) (fun i k ω => ?_) hρ hρt hLib hP i0).trans
    (mul_le_mul_right (lintegral_mono fun ω => ?_) _))
  · rw [paid_by_skill, paid_by_skill]; exact Finset.sum_le_sum fun i _ => late_le hb i _ ω
  · cases k with
    | zero => exact hle i
    | succ k => exact (hb i k ω).trans (hle i)
  · dsimp only
    rw [paid_by_skill, paid_by_skill, ← Finset.sum_add_distrib]; exact Finset.sum_le_sum fun i _ => le_late i _ ω

/-- With all campaigns: some agent loses at most `4 (loss + ∑ b)`, whoever it is compared with. -/
theorem campaign_seen_four [Finite O] [Nonempty I] (hy : ∀ i k, Measurable (y i k)) (hgm : ∀ i k, Measurable (g i k)) (hs : ∀ i k ω ω', (∀ j ≤ k, y i j ω = y i j ω') → g i k ω = g i k ω')
    (hbt : ∀ i, b i ≠ ⊤) (hb : ∀ i k ω, g i k ω ≤ b i) (i0 : I) : ∃ P, Greedy μ y (late b g) N Set.univ 1 P ∧ ∀ σ : List (I × O) → I,
      ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g (runs i0 P) ω t ∂μ ≤ 4 * (∫⁻ ω, ∑ t ∈ Finset.range N, paid y g σ ω t ∂μ + (∑ i, b i) * μ Set.univ) := by
  obtain ⟨P, hP⟩ := greedy_exists (μ := μ) (y := y) (f := late b g) (N := N) hy
  refine ⟨P, hP, fun σ => (campaign_seen (σ := σ) hy hgm hs hbt hb le_rfl ENNReal.one_ne_top (fun _ => Set.mem_univ _) hP i0).trans ?_⟩
  rw [mul_one]
  refine mul_le_mul_right ?_ _
  rw [← lintegral_const, ← lintegral_add_right _ measurable_const]
  exact lintegral_mono fun ω => add_le_add le_rfl (Finset.sum_le_sum fun i _ => by split_ifs <;> simp)
end Any
end Check
end Practice
end Bamdp
#print axioms Bamdp.Practice.Check.whole_life
#print axioms Bamdp.Practice.Check.campaign_mean
#print axioms Bamdp.Practice.Check.campaign_seen_four
