import BamdpPractice
/-! Libraries of agents: what one agent can do without a prior, and which priors need many. -/
open MeasureTheory Finset
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Library

section One
variable {Ω I O : Type*} [Fintype I]

/-- What practices of skill `i` have lost so far, read off the outcomes. -/
noncomputable def spent (seen : O → ℝ≥0∞) (i : I) : List (I × O) → ℝ≥0∞
  | [] => 0
  | e :: H => (if e.1 = i then seen e.2 else 0) + spent seen i H

/-- The rule: practise the skill that has lost least so far. It uses no prior and no lots. -/
def LeastSpent (seen : O → ℝ≥0∞) (r : List (I × O) → I) : Prop := ∀ H j, spent seen (r H) H ≤ spent seen j H

theorem leastSpent_exists [Nonempty I] (seen : O → ℝ≥0∞) : ∃ r : List (I × O) → I, LeastSpent seen r := by
  choose r hr using fun H : List (I × O) => Finite.exists_min fun i => spent seen i H
  exact ⟨r, hr⟩

variable {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞} {seen : O → ℝ≥0∞} {B : ℝ≥0∞} {r σ : List (I × O) → I} {ω : Ω}

lemma spent_eq (hf : ∀ i k ω, f i k ω = seen (y i k ω)) (i : I) (t : ℕ) :
    spent seen i (hist y σ ω t) = ∑ k ∈ range (tries i (hist y σ ω t)), f i k ω := by
  induction t with
  | zero => simp [hist, spent, tries]
  | succ t ih =>
    rw [tries_step]
    simp only [hist, spent, ih]
    by_cases h : σ (hist y σ ω t) = i
    · rw [ite_eq_left h, ite_eq_left h, sum_range_succ, hf, add_comm, h]
    · rw [ite_eq_right h, ite_eq_right h, zero_add, add_zero]

lemma paid_eq (t : ℕ) : ∑ s ∈ range t, paid y f σ ω s = ∑ i, ∑ k ∈ range (tries i (hist y σ ω t)), f i k ω := by
  induction t with
  | zero => simp [hist, tries]
  | succ t ih =>
    rw [sum_range_succ, ih]
    have h : ∀ i, ∑ k ∈ range (tries i (hist y σ ω (t + 1))), f i k ω =
        ∑ k ∈ range (tries i (hist y σ ω t)), f i k ω + if σ (hist y σ ω t) = i then paid y f σ ω t else 0 := fun i => by
      rw [tries_step]
      by_cases h : σ (hist y σ ω t) = i
      · rw [ite_eq_left h, ite_eq_left h, sum_range_succ, paid, h]
      · rw [ite_eq_right h, ite_eq_right h, add_zero, add_zero]
    simp only [h, sum_add_distrib, sum_ite_eq, mem_univ, ite_true]

/-- **One agent for all priors.** In every world, whatever the courses, tied together or not, harmful or not: the agent that always practises the skill that has lost least so far loses
at most `K` times what any other agent loses in that world, plus `(K - 1) B`. `B`: the most one practice can lose. -/
theorem one_for_all (hf : ∀ i k ω, f i k ω = seen (y i k ω)) (hB : ∀ i k ω, f i k ω ≤ B) (hr : LeastSpent seen r) (σ : List (I × O) → I) (N : ℕ) (ω : Ω) :
    ∑ t ∈ range N, paid y f r ω t ≤ Fintype.card I * ∑ t ∈ range N, paid y f σ ω t + (Fintype.card I - 1 : ℕ) * B := by
  let c : ℕ → I → ℝ≥0∞ := fun t i => ∑ k ∈ range (tries i (hist y r ω t)), f i k ω
  have inv : ∀ t i j, c t i ≤ c t j + B := fun t => by
    induction t with
    | zero => intro i j; simp [c, hist, tries]
    | succ t ih =>
      intro i j
      have up : c t j ≤ c (t + 1) j := sum_le_sum_of_subset (range_mono (tries_mono j (Nat.le_succ t)))
      by_cases h : r (hist y r ω t) = i
      · have e : c (t + 1) i = c t i + f i (tries i (hist y r ω t)) ω := by simp only [c]; rw [tries_step, ite_eq_left h, sum_range_succ]
        have h1 := hr (hist y r ω t) j
        rw [spent_eq hf, spent_eq hf, h] at h1
        rw [e]; exact add_le_add (h1.trans up) (hB _ _ _)
      · have e : c (t + 1) i = c t i := by simp only [c]; rw [tries_step, ite_eq_right h, add_zero]
        rw [e]; exact (ih i j).trans (add_le_add up le_rfl)
  obtain ⟨i, -, hi⟩ : ∃ i ∈ univ, tries i (hist y r ω N) ≤ tries i (hist y σ ω N) :=
    exists_le_of_sum_le ⟨r [], mem_univ _⟩ (by rw [sum_tries, sum_tries, hist_length, hist_length])
  have h1 : c N i ≤ ∑ t ∈ range N, paid y f σ ω t := by
    rw [paid_eq]
    exact (sum_le_sum_of_subset (range_mono hi)).trans (single_le_sum (f := fun i => ∑ k ∈ range (tries i (hist y σ ω N)), f i k ω) (fun _ _ => zero_le) (mem_univ i))
  rw [paid_eq]
  change ∑ j, c N j ≤ _
  rw [← add_sum_erase _ _ (mem_univ i)]
  have hK : 1 ≤ Fintype.card I := Fintype.card_pos_iff.2 ⟨i⟩
  calc _ ≤ c N i + ∑ _j ∈ univ.erase i, (c N i + B) := by gcongr with j; exact inv N j i
    _ = c N i + (Fintype.card I - 1 : ℕ) * (c N i + B) := by rw [sum_const, card_erase_of_mem (mem_univ i), card_univ, nsmul_eq_mul]
    _ = Fintype.card I * c N i + (Fintype.card I - 1 : ℕ) * B := by
        obtain ⟨n, hn⟩ : ∃ n, Fintype.card I = n + 1 := ⟨_, (Nat.sub_add_cancel hK).symm⟩
        rw [hn]; push_cast [Nat.add_sub_cancel]; ring
    _ ≤ _ := by gcongr

/-- The same for every prior and against agents that draw lots `s`. -/
theorem one_for_all_priors [MeasurableSpace Ω] {S : Type*} [MeasurableSpace S] (μ : Measure Ω) [IsProbabilityMeasure μ] (ν : Measure S) [IsProbabilityMeasure ν]
    (hf : ∀ i k ω, f i k ω = seen (y i k ω)) (hB : ∀ i k ω, f i k ω ≤ B) (hr : LeastSpent seen r) (σ : S → List (I × O) → I) (N : ℕ) :
    ∫⁻ ω, ∑ t ∈ range N, paid y f r ω t ∂μ ≤ Fintype.card I * ∫⁻ s, ∫⁻ ω, ∑ t ∈ range N, paid y f (σ s) ω t ∂μ ∂ν + (Fintype.card I - 1 : ℕ) * B := by
  have h1 : ∀ s, ∫⁻ ω, ∑ t ∈ range N, paid y f r ω t ∂μ ≤ Fintype.card I * ∫⁻ ω, ∑ t ∈ range N, paid y f (σ s) ω t ∂μ + (Fintype.card I - 1 : ℕ) * B := fun s =>
    (lintegral_mono fun ω => one_for_all hf hB hr (σ s) N ω).trans (le_of_eq (by
      rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _), lintegral_const, measure_univ, mul_one]))
  calc _ = ∫⁻ _s : S, ∫⁻ ω, ∑ t ∈ range N, paid y f r ω t ∂μ ∂ν := by rw [lintegral_const, measure_univ, mul_one]
    _ ≤ _ := lintegral_mono h1
    _ = _ := by rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _), lintegral_const, measure_univ, mul_one]

/-- Lots among the members of a library never beat its best member under one belief. -/
theorem lots_no_help {A : Type*} (Lib : Finset A) (hL : Lib.Nonempty) (w loss : A → ℝ≥0∞) (hw : ∑ a ∈ Lib, w a = 1) : ∃ a ∈ Lib, loss a ≤ ∑ b ∈ Lib, w b * loss b := by
  obtain ⟨a, ha, h⟩ := exists_min_image Lib loss hL
  refine ⟨a, ha, ?_⟩
  calc loss a = ∑ b ∈ Lib, w b * loss a := by rw [← sum_mul, hw, one_mul]
    _ ≤ _ := sum_le_sum fun b hb => by gcongr; exact h b hb
end One

/-! ### Practice that harms -/
section Harm
variable {I : Type*} [Fintype I]

/-- World `n`: skill `i` is free for its first `n i` practices, and loses 1 from then on. -/
noncomputable def turns (i : I) (k : ℕ) (n : I → ℕ) : ℝ≥0∞ := if k < n i then 0 else 1

/-- If practice may harm, some agent loses nothing in each world `n` with `∑ n i = N`, and a library that loses nothing in all of them, as any finite factor asks, has a member for each. -/
theorem harm_needs_all {N : ℕ} (Lib : Finset (List (I × ℝ≥0∞) → I))
    (h : ∀ n ∈ piAntidiag univ N, ∃ σ ∈ Lib, ∑ t ∈ range N, paid turns turns σ n t = 0) : (piAntidiag (univ : Finset I) N).card ≤ Lib.card := by
  -- an agent that has lost nothing has only seen zeros
  let blind : (List (I × ℝ≥0∞) → I) → ℕ → List (I × ℝ≥0∞) := fun σ t => hist (fun _ _ (_ : Unit) => (0 : ℝ≥0∞)) σ () t
  rcases (piAntidiag (univ : Finset I) N).eq_empty_or_nonempty with he | ⟨n₀, hn₀⟩
  · rw [he, card_empty]; exact Nat.zero_le _
  haveI : Nonempty (List (I × ℝ≥0∞) → I) := ⟨(h n₀ hn₀).choose⟩
  choose! g hg h0 using h
  have key : ∀ n ∈ piAntidiag (univ : Finset I) N, n = fun i => tries i (blind (g n) N) := fun n hn => by
    have hz : ∀ t < N, paid turns turns (g n) n t = 0 := fun t ht => (sum_eq_zero_iff.1 (h0 n hn)) t (mem_range.2 ht)
    have e : ∀ t ≤ N, hist turns (g n) n t = blind (g n) t := fun t => by
      induction t with
      | zero => exact fun _ => rfl
      | succ t ih =>
        intro ht
        have := hz t (by omega)
        rw [paid] at this
        simp only [hist, blind]; rw [this, ih (by omega)]
    have hle : ∀ i, tries i (hist turns (g n) n N) ≤ n i := fun i => by
      by_contra hc
      obtain ⟨s, hs, h1, h2⟩ := visit_of_lt (not_le.1 hc)
      have := hz s hs
      rw [paid, h1, h2, turns, ite_eq_right (lt_irrefl _)] at this; exact one_ne_zero this
    have hs : ∑ i, tries i (hist turns (g n) n N) = ∑ i, n i := by rw [sum_tries, hist_length, (mem_piAntidiag.1 hn).1]
    funext i
    rw [← e N le_rfl]
    exact ((sum_eq_sum_iff_of_le fun i _ => hle i).1 hs i (mem_univ i)).symm
  exact card_le_card_of_injOn g hg fun n hn m hm hnm => by rw [key n hn, key m hm, hnm]

/-- And such an agent exists for each. -/
theorem harm_each {N : ℕ} {n : I → ℕ} (hn : n ∈ piAntidiag univ N) [Nonempty I] : ∃ σ : List (I × ℝ≥0∞) → I, ∑ t ∈ range N, paid turns turns σ n t = 0 := by
  let σ : List (I × ℝ≥0∞) → I := fun H => if h : ∃ i, tries i H < n i then h.choose else Classical.arbitrary I
  refine ⟨σ, sum_eq_zero fun t ht => ?_⟩
  have h1 : ∃ i, tries i (hist turns σ n t) < n i := by
    obtain ⟨i, -, hi⟩ : ∃ i ∈ univ, tries i (hist turns σ n t) < n i := exists_lt_of_sum_lt (by rw [sum_tries, hist_length, (mem_piAntidiag.1 hn).1]; exact mem_range.1 ht)
    exact ⟨i, hi⟩
  have h2 : tries (σ (hist turns σ n t)) (hist turns σ n t) < n (σ (hist turns σ n t)) := by
    have e : σ (hist turns σ n t) = h1.choose := dite_eq_left h1
    rw [e]; exact h1.choose_spec
  rw [paid, turns, ite_eq_left h2]
end Harm

/-! ### Known courses that practice never harms -/
section Certain
variable {Ω I O : Type*} [Fintype I]

/-- In a world where practice never makes a skill worse, staying with one skill for life loses at most what any agent loses. So `K` agents hold the best of each such world. -/
theorem stay (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ) (ω : Ω) (hA : ∀ i k, f i (k + 1) ω ≤ f i k ω) (σ : List (I × O) → I) (N : ℕ) :
    ∃ i, ∑ t ∈ range N, paid y f (fun _ => i) ω t ≤ ∑ t ∈ range N, paid y f σ ω t := by
  have eq : ∀ (τ : List (I × O) → I) t, ∑ s ∈ range t, paid y f τ ω s = ∑ i, ∑ k ∈ range (tries i (hist y τ ω t)), f i k ω := fun τ t => by
    induction t with
    | zero => simp [hist, tries]
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h : ∀ i, ∑ k ∈ range (tries i (hist y τ ω (t + 1))), f i k ω =
          ∑ k ∈ range (tries i (hist y τ ω t)), f i k ω + if τ (hist y τ ω t) = i then paid y f τ ω t else 0 := fun i => by
        rw [tries_step]
        by_cases h : τ (hist y τ ω t) = i
        · rw [ite_eq_left h, ite_eq_left h, sum_range_succ, paid, h]
        · rw [ite_eq_right h, ite_eq_right h, add_zero, add_zero]
      simp only [h, sum_add_distrib, sum_ite_eq, mem_univ, ite_true]
  have own : ∀ i, ∑ t ∈ range N, paid y f (fun _ => i) ω t = ∑ k ∈ range N, f i k ω := fun i => by
    refine sum_congr rfl fun t _ => ?_
    have : ∀ t, tries i (hist y (fun _ => i) ω t) = t := fun t => by
      induction t with
      | zero => rfl
      | succ t ih => rw [tries_step, ite_eq_left rfl]; exact congrArg (· + 1) ih
    rw [paid, this t]
  rcases Nat.eq_zero_or_pos N with rfl | hN
  · exact ⟨σ [], by simp⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨i, -, hi⟩ := exists_min_image univ (fun i => ∑ k ∈ range N, f i k ω) ⟨σ [], mem_univ _⟩
  refine ⟨i, ?_⟩
  rw [own, eq]
  -- the mean of the first `n` losses is at least that of the first `N`
  have mean : ∀ j n, n ≤ N → (n : ℝ) * ∑ k ∈ range N, f j k ω ≤ N * ∑ k ∈ range n, f j k ω := fun j n hn => by
    have an : Antitone fun k => f j k ω := antitone_nat_of_succ_le (hA j)
    have h1 : ∑ k ∈ range N, f j k ω = ∑ k ∈ range n, f j k ω + ∑ k ∈ Ico n N, f j k ω := (sum_range_add_sum_Ico _ hn).symm
    have h2 : ∑ k ∈ Ico n N, f j k ω ≤ (N - n) * f j n ω := by
      refine (sum_le_card_nsmul _ _ (f j n ω) fun k hk => an (mem_Ico.1 hk).1).trans (le_of_eq ?_)
      rw [Nat.card_Ico, nsmul_eq_mul, Nat.cast_sub hn]
    have h3 : (n : ℝ) * f j n ω ≤ ∑ k ∈ range n, f j k ω := by
      refine le_trans (le_of_eq ?_) (card_nsmul_le_sum _ _ (f j n ω) fun k hk => an (mem_range.1 hk).le)
      rw [card_range, nsmul_eq_mul]
    have h4 : (0 : ℝ) ≤ N - n := sub_nonneg.2 (by exact_mod_cast hn)
    rw [h1]; nlinarith [mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) n), mul_le_mul_of_nonneg_left h3 h4]
  have hsum : ∑ j, (tries j (hist y σ ω N) : ℝ) = N := by exact_mod_cast (sum_tries (I := I) (H := hist y σ ω N)).trans (hist_length N)
  have hle : ∀ j, tries j (hist y σ ω N) ≤ N := fun j => by
    have := single_le_sum (f := fun j => tries j (hist y σ ω N)) (fun _ _ => Nat.zero_le _) (mem_univ j)
    rwa [sum_tries, hist_length] at this
  refine le_of_mul_le_mul_left ?_ hN'
  calc (N : ℝ) * ∑ k ∈ range N, f i k ω = ∑ j, (tries j (hist y σ ω N) : ℝ) * ∑ k ∈ range N, f i k ω := by rw [← sum_mul, hsum]
    _ ≤ ∑ j, (tries j (hist y σ ω N) : ℝ) * ∑ k ∈ range N, f j k ω := sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (hi j (mem_univ j)) (Nat.cast_nonneg _)
    _ ≤ ∑ j, (N : ℝ) * ∑ k ∈ range (tries j (hist y σ ω N)), f j k ω := sum_le_sum fun j _ => mean j _ (hle j)
    _ = _ := by rw [← mul_sum]
end Certain

/-! ### Which skill can be good is what the prior knows -/
namespace Keys
section Many
variable {m : ℕ} {β : Type*} [Fintype β]

lemma paid_split {Ω I O : Type*} [Fintype I] (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ) (σ : List (I × O) → I) (ω : Ω) (t : ℕ) :
    ∑ s ∈ range t, paid y f σ ω s = ∑ i, ∑ k ∈ range (tries i (hist y σ ω t)), f i k ω := by
  induction t with
  | zero => simp [hist, tries]
  | succ t ih =>
    rw [sum_range_succ, ih]
    have h : ∀ i, ∑ k ∈ range (tries i (hist y σ ω (t + 1))), f i k ω =
        ∑ k ∈ range (tries i (hist y σ ω t)), f i k ω + if σ (hist y σ ω t) = i then paid y f σ ω t else 0 := fun i => by
      rw [tries_step]
      by_cases h : σ (hist y σ ω t) = i
      · rw [ite_eq_left h, ite_eq_left h, sum_range_succ, paid, h]
      · rw [ite_eq_right h, ite_eq_right h, add_zero, add_zero]
    simp only [h, sum_add_distrib, sum_ite_eq, mem_univ, ite_true]

/-- Skills are pairs (level `j`, name `b`). Only `(j, x j)` can be good. If it is, it loses 1 for `M * R ^ j` practices and nothing from then on; any other skill loses 1 for ever.
The skill's type `ω j` settles its course, and practice never harms. What is seen is the loss. -/
noncomputable def course (M R : ℕ) (x : Fin m → β) (i : Fin m × β) (k : ℕ) (ω : Fin m → Bool) : ℝ := if i.2 = x i.1 ∧ ω i.1 = true ∧ M * R ^ (i.1 : ℕ) ≤ k then 0 else 1

/-- The levels are independent, each good with chance `1 - 1 / R`. -/
noncomputable def chance (R : ℕ) (ω : Fin m → Bool) : ℝ := ∏ j, if ω j then 1 - 1 / (R : ℝ) else 1 / (R : ℝ)

/-- What an agent loses on average in a life of `M * R ^ m` practices. -/
noncomputable def cost (M R : ℕ) (x : Fin m → β) (σ : List ((Fin m × β) × ℝ) → Fin m × β) : ℝ :=
  ∑ ω, chance R ω * ∑ t ∈ range (M * R ^ m), paid (course M R x) (course M R x) σ ω t

lemma course_antitone {R : ℕ} (x : Fin m → β) (i : Fin m × β) (k : ℕ) (ω : Fin m → Bool) : course M R x i (k + 1) ω ≤ course M R x i k ω := by
  unfold course
  split_ifs with h1 h2 h2
  · exact le_rfl
  · exact zero_le_one
  · exact absurd ⟨h2.1, h2.2.1, h2.2.2.trans (Nat.le_succ k)⟩ h1
  · exact le_rfl

lemma course_nonneg {R : ℕ} (x : Fin m → β) (i : Fin m × β) (k : ℕ) (ω : Fin m → Bool) : 0 ≤ course M R x i k ω := by unfold course; split_ifs <;> norm_num
lemma course_le {R : ℕ} (x : Fin m → β) (i : Fin m × β) (k : ℕ) (ω : Fin m → Bool) : course M R x i k ω ≤ 1 := by unfold course; split_ifs <;> norm_num

variable {M R : ℕ}

lemma sum_prod (g : Fin m → Bool → ℝ) : ∑ ω : Fin m → Bool, ∏ j, g j (ω j) = ∏ j, (g j true + g j false) := by
  have h := Finset.prod_univ_sum (fun _ : Fin m => (univ : Finset Bool)) g
  rw [Fintype.piFinset_univ] at h
  rw [← h]; exact prod_congr rfl fun j _ => by rw [Fintype.sum_bool]

lemma chance_nonneg (hR : 1 ≤ R) (ω : Fin m → Bool) : 0 ≤ chance R ω := by
  have h1 : (1 : ℝ) / R ≤ 1 := by rw [div_le_one (by positivity)]; exact_mod_cast hR
  refine prod_nonneg fun j _ => ?_
  split_ifs
  · linarith
  · positivity

lemma chance_sum : ∑ ω : Fin m → Bool, chance R ω = 1 := by
  have h := sum_prod (m := m) fun _ b => if b then 1 - 1 / (R : ℝ) else 1 / (R : ℝ)
  unfold chance; rw [h]; simp

/-- The first `l` levels are all bad with chance `R ^ (-l)`. -/
lemma chance_bad (l : ℕ) (hl : l ≤ m) : ∑ ω : Fin m → Bool, chance R ω * (if ∀ j : Fin m, (j : ℕ) < l → ω j = false then (1 : ℝ) else 0) = (1 / (R : ℝ)) ^ l := by
  have e : ∀ ω : Fin m → Bool, (if ∀ j : Fin m, (j : ℕ) < l → ω j = false then (1 : ℝ) else 0) = ∏ j : Fin m, if (j : ℕ) < l ∧ ω j = true then (0 : ℝ) else 1 := fun ω => by
    by_cases h : ∀ j : Fin m, (j : ℕ) < l → ω j = false
    · rw [ite_eq_left h, prod_eq_one]
      exact fun j _ => ite_eq_right fun hj => by rw [h j hj.1] at hj; exact Bool.noConfusion hj.2
    · rw [ite_eq_right h]
      push Not at h
      obtain ⟨j, h1, h2⟩ := h
      exact (prod_eq_zero (i := j) (mem_univ j) (by rw [ite_eq_left]; exact ⟨h1, by simpa using h2⟩)).symm
  have h := sum_prod (m := m) fun j b => (if b then 1 - 1 / (R : ℝ) else 1 / (R : ℝ)) * if (j : ℕ) < l ∧ b = true then (0 : ℝ) else 1
  have h2 : ∀ ω : Fin m → Bool, chance R ω * (if ∀ j : Fin m, (j : ℕ) < l → ω j = false then (1 : ℝ) else 0) =
      ∏ j, (if ω j then 1 - 1 / (R : ℝ) else 1 / (R : ℝ)) * if (j : ℕ) < l ∧ ω j = true then (0 : ℝ) else 1 := fun ω => by rw [e, chance, ← prod_mul_distrib]
  rw [sum_congr rfl fun ω _ => h2 ω, h]
  have h3 : ∀ j : Fin m, ((if true = true then 1 - 1 / (R : ℝ) else 1 / (R : ℝ)) * (if (j : ℕ) < l ∧ true = true then (0 : ℝ) else 1) +
      (if false = true then 1 - 1 / (R : ℝ) else 1 / (R : ℝ)) * if (j : ℕ) < l ∧ false = true then (0 : ℝ) else 1) = if (j : ℕ) < l then 1 / (R : ℝ) else 1 := fun j => by
    by_cases hj : (j : ℕ) < l <;> simp [hj]
  rw [prod_congr rfl fun j _ => h3 j, Fin.prod_univ_eq_prod_range (fun j => if j < l then 1 / (R : ℝ) else 1) m, prod_ite, prod_const_one, mul_one, prod_const]
  congr 1
  rw [show (range m).filter (fun j => j < l) = range l by ext j; simp only [mem_filter, mem_range]; omega, card_range]

/-! #### The lower bound for one agent -/

/-- What the agent does as long as it only sees losses. -/
noncomputable def dark (σ : List ((Fin m × β) × ℝ) → Fin m × β) (t : ℕ) : List ((Fin m × β) × ℝ) := hist (fun _ _ (_ : Unit) => (1 : ℝ)) σ () t

lemma dark_eq (x : Fin m → β) (σ : List ((Fin m × β) × ℝ) → Fin m × β) (ω : Fin m → Bool) (t : ℕ) (h : ∀ j, ω j = true → tries (j, x j) (dark σ t) ≤ M * R ^ (j : ℕ)) :
    hist (course M R x) σ ω t = dark σ t ∧ ∀ s < t, paid (course M R x) (course M R x) σ ω s = 1 := by
  induction t with
  | zero => exact ⟨rfl, fun s hs => absurd hs (Nat.not_lt_zero s)⟩
  | succ t ih =>
    obtain ⟨h1, h2⟩ := ih fun j hj => (tries_mono (j, x j) (Nat.le_succ t)).trans (h j hj)
    have e : paid (course M R x) (course M R x) σ ω t = 1 := by
      rw [paid, h1, course, ite_eq_right]
      rintro ⟨a, b, c⟩
      have h3 := h _ b
      rw [← a] at h3
      have h4 : tries (σ (dark σ t)) (dark σ (t + 1)) = tries (σ (dark σ t)) (dark σ t) + 1 := by
        unfold dark; rw [tries_step, ite_eq_left rfl]
      change tries (σ (dark σ t)) (dark σ (t + 1)) ≤ _ at h3
      exact absurd c (by rw [h4] at h3; exact not_le.2 h3)
    refine ⟨?_, fun s hs => ?_⟩
    · unfold dark
      simp only [hist]
      rw [paid] at e
      rw [e, h1]; rfl
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hs with h' | rfl
      · exact h2 s h'
      · exact e

/-- Names of level `j` that the agent gives more than `M R ^ j` of its first `M R ^ (j + 1)` practices, if it sees only losses. -/
noncomputable def heavy (M R : ℕ) (σ : List ((Fin m × β) × ℝ) → Fin m × β) (j : Fin m) : Finset β := univ.filter fun b => M * R ^ (j : ℕ) < tries (j, b) (dark σ (M * R ^ ((j : ℕ) + 1)))

lemma heavy_card (hR : 1 ≤ R) (σ : List ((Fin m × β) × ℝ) → Fin m × β) (j : Fin m) : (heavy M R σ j).card ≤ R - 1 := by
  by_contra hc
  have h1 : (heavy M R σ j).card * (M * R ^ (j : ℕ) + 1) ≤ M * R ^ ((j : ℕ) + 1) := by
    calc _ = ∑ _b ∈ heavy M R σ j, (M * R ^ (j : ℕ) + 1) := by rw [sum_const, smul_eq_mul]
      _ ≤ ∑ b ∈ heavy M R σ j, tries (j, b) (dark σ (M * R ^ ((j : ℕ) + 1))) := sum_le_sum fun b hb => (mem_filter.1 hb).2
      _ ≤ ∑ b, tries (j, b) (dark σ (M * R ^ ((j : ℕ) + 1))) := sum_le_sum_of_subset (subset_univ _)
      _ ≤ ∑ l, ∑ b, tries (l, b) (dark σ (M * R ^ ((j : ℕ) + 1))) := single_le_sum (f := fun l => ∑ b, tries (l, b) (dark σ (M * R ^ ((j : ℕ) + 1)))) (fun _ _ => Nat.zero_le _) (mem_univ j)
      _ = _ := by rw [← Fintype.sum_prod_type' (f := fun l b => tries (l, b) (dark σ (M * R ^ ((j : ℕ) + 1))))]; exact sum_tries.trans (hist_length _)
  have h2 : R ≤ (heavy M R σ j).card := by omega
  have h3 := (Nat.mul_le_mul_right (M * R ^ (j : ℕ) + 1) h2).trans h1
  have h4 : R * (M * R ^ (j : ℕ)) = M * R ^ ((j : ℕ) + 1) := by rw [pow_succ]; ring
  rw [mul_add, h4] at h3; omega

/-- Every level whose key is not among the agent's heavy names costs it `M (R - 1)` on average. -/
theorem cost_ge (hR : 1 ≤ R) (x : Fin m → β) (σ : List ((Fin m × β) × ℝ) → Fin m × β) :
    M * ((R : ℝ) - 1) * ((univ.filter fun j => x j ∉ heavy M R σ j).card : ℝ) ≤ cost M R x σ := by
  have hR0 : (0 : ℝ) < R := by exact_mod_cast hR
  have hR1 : (1 : ℝ) ≤ R := by exact_mod_cast hR
  let bad : ℕ → (Fin m → Bool) → ℝ := fun l ω => if ∀ j : Fin m, (j : ℕ) < l → ω j = false then 1 else 0
  have tele : ∀ (g : ℕ → ℝ) (_ : ∀ t, 0 ≤ g t) (n : ℕ), ∑ l ∈ range n, ∑ t ∈ Ico (M * R ^ l) (M * R ^ (l + 1)), g t ≤ ∑ t ∈ range (M * R ^ n), g t := fun g hg n => by
    induction n with
    | zero => simpa using sum_nonneg fun t _ => hg t
    | succ n ih => rw [sum_range_succ, ← sum_range_add_sum_Ico g (Nat.mul_le_mul_left M (Nat.pow_le_pow_right hR (Nat.le_succ n)))]; gcongr
  have path : ∀ ω, ∑ j : Fin m, (if x j ∉ heavy M R σ j then bad j ω * ((R - 1) * (M * R ^ (j : ℕ))) else 0) ≤ ∑ t ∈ range (M * R ^ m), paid (course M R x) (course M R x) σ ω t := fun ω => by
    refine le_trans ?_ (tele (paid (course M R x) (course M R x) σ ω) (fun t => course_nonneg x _ _ ω) m)
    rw [← Fin.sum_univ_eq_sum_range (fun l => ∑ t ∈ Ico (M * R ^ l) (M * R ^ (l + 1)), paid (course M R x) (course M R x) σ ω t) m]
    refine sum_le_sum fun j _ => ?_
    have h0 : 0 ≤ ∑ t ∈ Ico (M * R ^ (j : ℕ)) (M * R ^ ((j : ℕ) + 1)), paid (course M R x) (course M R x) σ ω t := sum_nonneg fun t _ => course_nonneg x _ _ ω
    by_cases h1 : x j ∉ heavy M R σ j
    · rw [ite_eq_left h1]
      by_cases h2 : ∀ l : Fin m, (l : ℕ) < j → ω l = false
      · simp only [bad]
        rw [ite_eq_left h2, one_mul]
        have h3 := (dark_eq (M := M) (R := R) x σ ω (M * R ^ ((j : ℕ) + 1)) fun l hl => by
          rcases lt_trichotomy (l : ℕ) j with h | h | h
          · rw [h2 l h] at hl; exact Bool.noConfusion hl
          · obtain rfl : l = j := Fin.ext h
            simpa only [heavy, mem_filter, mem_univ, true_and, not_lt] using h1
          · have h4 : tries (l, x l) (dark σ (M * R ^ ((j : ℕ) + 1))) ≤ M * R ^ ((j : ℕ) + 1) := by
              have := single_le_sum (f := fun i => tries i (dark σ (M * R ^ ((j : ℕ) + 1)))) (fun _ _ => Nat.zero_le _) (mem_univ (l, x l))
              rw [sum_tries] at this; exact this.trans (hist_length _).le
            exact h4.trans (Nat.mul_le_mul_left M (Nat.pow_le_pow_right hR h))).2
        rw [sum_congr rfl fun t ht => h3 t (mem_Ico.1 ht).2, sum_const, Nat.card_Ico, nsmul_eq_mul, mul_one, Nat.cast_sub (Nat.mul_le_mul_left M (Nat.pow_le_pow_right hR (Nat.le_succ _)))]
        push_cast; rw [pow_succ]; linarith
      · simp only [bad]; rw [ite_eq_right h2, zero_mul]; exact h0
    · rw [ite_eq_right h1]; exact h0
  calc M * ((R : ℝ) - 1) * ((univ.filter fun j => x j ∉ heavy M R σ j).card : ℝ) = ∑ j : Fin m, if x j ∉ heavy M R σ j then M * ((R : ℝ) - 1) else 0 := by
        rw [← sum_filter, sum_const, nsmul_eq_mul, mul_comm]
    _ = ∑ j : Fin m, if x j ∉ heavy M R σ j then (∑ ω, chance R ω * bad j ω) * ((R - 1) * (M * R ^ (j : ℕ))) else 0 := sum_congr rfl fun j _ => by
        rw [chance_bad (R := R) (j : ℕ) j.2.le]
        congr 1
        rw [one_div, inv_pow]; field_simp
    _ = ∑ ω, chance R ω * ∑ j : Fin m, (if x j ∉ heavy M R σ j then bad j ω * ((R - 1) * (M * R ^ (j : ℕ))) else 0) := by
        rw [sum_congr rfl fun ω _ => mul_sum _ _ _, sum_comm]
        refine sum_congr rfl fun j _ => ?_
        by_cases h : x j ∉ heavy M R σ j
        · simp only [ite_eq_left h]; rw [sum_mul]; exact sum_congr rfl fun ω _ => by ring
        · simp only [ite_eq_right h, mul_zero, sum_const_zero]
    _ ≤ _ := sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (path ω) (chance_nonneg hR ω)
/-! #### The agent that knows the keys -/

/-- The first level whose key has not been tried through. -/
noncomputable def nextKey [NeZero m] (M R : ℕ) (x : Fin m → β) (H : List ((Fin m × β) × ℝ)) : Fin m :=
  if h : (univ.filter fun j : Fin m => tries (j, x j) H ≤ M * R ^ (j : ℕ)).Nonempty then (univ.filter fun j : Fin m => tries (j, x j) H ≤ M * R ^ (j : ℕ)).min' h else 0

/-- Practise the key of the first level that has not been tried through; once a skill has shown no loss, repeat it. -/
noncomputable def keyed [NeZero m] (M R : ℕ) (x : Fin m → β) (H : List ((Fin m × β) × ℝ)) : Fin m × β :=
  match H with
  | [] => (0, x 0)
  | e :: H' => if e.2 = 0 then e.1 else (nextKey M R x (e :: H'), x (nextKey M R x (e :: H')))

/-- With `j` the first good level: only keys of levels up to `j` are practised, those below `j` at most `M R ^ l + 1` times, and once `j` is free it is all that is practised. -/
lemma keyed_inv [NeZero m] (x : Fin m → β) (ω : Fin m → Bool) (j : Fin m) (hj : ω j = true) (hl : ∀ l < j, ω l = false) (t : ℕ) :
    (∀ i, 0 < tries i (hist (course M R x) (keyed M R x) ω t) → ∃ l ≤ j, i = (l, x l)) ∧
    (∀ l < j, tries (l, x l) (hist (course M R x) (keyed M R x) ω t) ≤ M * R ^ (l : ℕ) + 1) ∧
    (M * R ^ (j : ℕ) < tries (j, x j) (hist (course M R x) (keyed M R x) ω t) → ∃ H, hist (course M R x) (keyed M R x) ω t = ((j, x j), 0) :: H) ∧
    ∀ e H, hist (course M R x) (keyed M R x) ω t = e :: H → e.2 = 0 → e.1 = (j, x j) := by
  induction t with
  | zero => exact ⟨fun i h => absurd h (lt_irrefl 0), fun l _ => Nat.zero_le _, fun h => absurd h (Nat.not_lt_zero _), fun e H h => by simp [hist] at h⟩
  | succ t ih =>
    obtain ⟨a, b, c, d⟩ := ih
    set H := hist (course M R x) (keyed M R x) ω t with hH
    -- what is practised next
    have act : keyed M R x H = (j, x j) ∨ (tries (j, x j) H ≤ M * R ^ (j : ℕ) ∧ ∃ l ≤ j, keyed M R x H = (l, x l) ∧ tries (l, x l) H ≤ M * R ^ (l : ℕ)) := by
      rcases H with _ | ⟨e, H'⟩
      · refine Or.inr ⟨Nat.zero_le _, 0, Fin.zero_le _, ?_, Nat.zero_le _⟩; simp only [keyed]
      · by_cases h : e.2 = 0
        · left; simp only [keyed]; rw [ite_eq_left h]; exact d e H' rfl h
        · right
          have h1 : tries (j, x j) (e :: H') ≤ M * R ^ (j : ℕ) := by
            by_contra h2
            obtain ⟨H'', h3⟩ := c (not_le.1 h2)
            exact h (by rw [(List.cons.inj h3).1])
          have h2 : (univ.filter fun j : Fin m => tries (j, x j) (e :: H') ≤ M * R ^ (j : ℕ)).Nonempty := ⟨j, mem_filter.2 ⟨mem_univ j, h1⟩⟩
          have h3 : nextKey M R x (e :: H') = _ := dite_eq_left h2
          refine ⟨h1, nextKey M R x (e :: H'), by rw [h3]; exact min'_le _ j (mem_filter.2 ⟨mem_univ j, h1⟩), ?_, by rw [h3]; exact (mem_filter.1 (min'_mem _ h2)).2⟩
          simp only [keyed]; rw [ite_eq_right h]
    have step : ∀ i, tries i (hist (course M R x) (keyed M R x) ω (t + 1)) = tries i H + if keyed M R x H = i then 1 else 0 := fun i => (tries_step i t).trans (by congr)
    have next : hist (course M R x) (keyed M R x) ω (t + 1) = (keyed M R x H, course M R x (keyed M R x H) (tries (keyed M R x H) H) ω) :: H := rfl
    have key : ∃ l ≤ j, keyed M R x H = (l, x l) := by
      rcases act with h | ⟨-, l, h1, h2, -⟩
      · exact ⟨j, le_rfl, h⟩
      · exact ⟨l, h1, h2⟩
    refine ⟨fun i hi => ?_, fun l hlj => ?_, fun h => ?_, fun e H' h h0 => ?_⟩
    · rw [step] at hi
      by_cases h : keyed M R x H = i
      · rw [← h]; exact key
      · rw [ite_eq_right h, add_zero] at hi; exact a i hi
    · rw [step]
      by_cases h : keyed M R x H = (l, x l)
      · rw [ite_eq_left h]
        rcases act with h1 | ⟨-, l', -, h2, h3⟩
        · rw [h1] at h; exact absurd (congrArg Prod.fst h) (ne_of_gt hlj)
        · rw [h2] at h; obtain rfl : l' = l := congrArg Prod.fst h
          omega
      · rw [ite_eq_right h, add_zero]; exact b l hlj
    · -- level `j` has just been, or already was, practised past its cost
      have h1 : keyed M R x H = (j, x j) ∧ M * R ^ (j : ℕ) ≤ tries (j, x j) H := by
        rw [step] at h
        by_cases h2 : keyed M R x H = (j, x j)
        · rw [ite_eq_left h2] at h; exact ⟨h2, by omega⟩
        · rw [ite_eq_right h2, add_zero] at h
          rcases act with h3 | ⟨h3, -⟩
          · exact absurd h3 h2
          · omega
      refine ⟨H, ?_⟩
      rw [next, h1.1, course, ite_eq_left ⟨rfl, hj, h1.2⟩]
    · rw [next] at h
      obtain ⟨rfl, -⟩ := List.cons.inj h
      obtain ⟨l, h1, h2⟩ := key
      change course M R x (keyed M R x H) _ ω = 0 at h0
      change keyed M R x H = _
      rw [h2] at h0 ⊢
      rcases h1.lt_or_eq with h3 | rfl
      · rw [course, ite_eq_right (by rintro ⟨-, h4, -⟩; rw [hl l h3] at h4; exact Bool.noConfusion h4)] at h0
        exact absurd h0 one_ne_zero
      · rfl

/-- The keyed agent loses at most `M (2 m + 1)` on average, however long life is. -/
theorem cost_keyed [NeZero m] (hM : 1 ≤ M) (hR : 1 ≤ R) (x : Fin m → β) : cost M R x (keyed M R x) ≤ M * (2 * m + 1) := by
  have hR0 : (0 : ℝ) < R := by exact_mod_cast hR
  let bad : ℕ → (Fin m → Bool) → ℝ := fun l ω => if ∀ j : Fin m, (j : ℕ) < l → ω j = false then 1 else 0
  have bad0 : ∀ l ω, 0 ≤ bad l ω := fun l ω => by simp only [bad]; split_ifs <;> norm_num
  have path : ∀ ω, ∑ t ∈ range (M * R ^ m), paid (course M R x) (course M R x) (keyed M R x) ω t ≤ ∑ l : Fin m, bad l ω * (M * (R : ℝ) ^ (l : ℕ) + 1) + bad m ω * (M * (R : ℝ) ^ m) := fun ω => by
    have nn : ∀ l : Fin m, 0 ≤ bad l ω * (M * (R : ℝ) ^ (l : ℕ) + 1) := fun l => mul_nonneg (bad0 _ _) (by positivity)
    by_cases h : ∀ j : Fin m, (j : ℕ) < m → ω j = false
    · have h1 : bad m ω = 1 := ite_eq_left h
      rw [h1, one_mul]
      refine le_trans ?_ (le_add_of_nonneg_left (sum_nonneg fun l _ => nn l))
      refine (sum_le_card_nsmul _ _ 1 fun t _ => course_le x _ _ ω).trans (le_of_eq ?_)
      rw [card_range, nsmul_eq_mul, mul_one, Nat.cast_mul, Nat.cast_pow]
    · push Not at h
      obtain ⟨j₀, -, h₀⟩ := h
      have hne : (univ.filter fun j : Fin m => ω j = true).Nonempty := ⟨j₀, mem_filter.2 ⟨mem_univ _, by simpa using h₀⟩⟩
      obtain ⟨j, hj, hmin⟩ : ∃ j, ω j = true ∧ ∀ l < j, ω l = false :=
        ⟨_, (mem_filter.1 (min'_mem _ hne)).2, fun l hl => by
          by_contra hc
          exact absurd (min'_le _ l (mem_filter.2 ⟨mem_univ l, by simpa using hc⟩)) (not_le.2 hl)⟩
      obtain ⟨a, b, -, -⟩ := keyed_inv (M := M) (R := R) x ω j hj hmin (M * R ^ m)
      refine le_trans ?_ (le_add_of_nonneg_right (mul_nonneg (bad0 _ _) (by positivity)))
      rw [paid_split]
      set H := hist (course M R x) (keyed M R x) ω (M * R ^ m)
      rw [Fintype.sum_prod_type]
      refine sum_le_sum fun l _ => ?_
      -- only the key of the level counts
      have h1 : ∑ b, ∑ k ∈ range (tries (l, b) H), course M R x (l, b) k ω = ∑ k ∈ range (tries (l, x l) H), course M R x (l, x l) k ω :=
        sum_eq_single (x l) (fun b _ hb => by
          have : tries (l, b) H = 0 := by
            by_contra hc
            obtain ⟨l', -, h⟩ := a _ (Nat.pos_of_ne_zero hc)
            obtain ⟨h2, h3⟩ := Prod.mk.inj h
            exact hb (by rw [h3, h2])
          rw [this]; simp) fun h => absurd (mem_univ _) h
      rw [h1]
      rcases le_or_gt l j with hlj | hlj
      · have h2 : bad l ω = 1 := ite_eq_left fun i hi => hmin i (lt_of_lt_of_le hi hlj)
        rw [h2, one_mul]
        rcases hlj.lt_or_eq with h3 | rfl
        · refine (sum_le_card_nsmul _ _ 1 fun t _ => course_le x _ _ ω).trans ?_
          rw [card_range, nsmul_eq_mul, mul_one]; exact_mod_cast b l h3
        · have h4 : ∑ k ∈ range (tries (l, x l) H), course M R x (l, x l) k ω ≤ ∑ k ∈ range (tries (l, x l) H), if k < M * R ^ (l : ℕ) then (1 : ℝ) else 0 :=
            sum_le_sum fun k _ => by
              unfold course
              by_cases h5 : k < M * R ^ (l : ℕ)
              · rw [ite_eq_left h5]; split_ifs <;> norm_num
              · rw [ite_eq_left ⟨rfl, hj, not_lt.1 h5⟩, ite_eq_right h5]
          refine h4.trans ?_
          rw [← sum_filter, sum_const, nsmul_eq_mul, mul_one]
          have h6 : ((range (tries (l, x l) H)).filter fun k => k < M * R ^ (l : ℕ)).card ≤ M * R ^ (l : ℕ) := by
            refine (card_le_card (t := range (M * R ^ (l : ℕ))) fun k hk => mem_range.2 (mem_filter.1 hk).2).trans (card_range _).le
          have h7 : (((range (tries (l, x l) H)).filter fun k => k < M * R ^ (l : ℕ)).card : ℝ) ≤ M * (R : ℝ) ^ (l : ℕ) := by exact_mod_cast h6
          linarith
      · have : tries (l, x l) H = 0 := by
          by_contra hc
          obtain ⟨l', h2, h⟩ := a _ (Nat.pos_of_ne_zero hc)
          obtain rfl : l = l' := congrArg Prod.fst h
          exact absurd h2 (not_le.2 hlj)
        rw [this]; simpa using nn l
  have pw : ∀ l : ℕ, (1 / (R : ℝ)) ^ l * (R : ℝ) ^ l = 1 := fun l => by rw [← mul_pow, one_div_mul_cancel hR0.ne', one_pow]
  have h1 : (1 : ℝ) / R ≤ 1 := by rw [div_le_one hR0]; exact_mod_cast hR
  calc cost M R x (keyed M R x) ≤ ∑ ω, chance R ω * (∑ l : Fin m, bad l ω * (M * (R : ℝ) ^ (l : ℕ) + 1) + bad m ω * (M * (R : ℝ) ^ m)) :=
        sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (path ω) (chance_nonneg hR ω)
    _ = ∑ l : Fin m, (∑ ω, chance R ω * bad l ω) * (M * (R : ℝ) ^ (l : ℕ) + 1) + (∑ ω, chance R ω * bad m ω) * (M * (R : ℝ) ^ m) := by
        simp only [mul_add (chance R _), sum_add_distrib, mul_sum]
        rw [sum_comm]
        congr 1
        · exact sum_congr rfl fun l _ => by rw [sum_mul]; exact sum_congr rfl fun ω _ => by ring
        · rw [sum_mul]; exact sum_congr rfl fun ω _ => by ring
    _ ≤ ∑ _l : Fin m, (2 * M : ℝ) + M := by
        have hM1 : (1 : ℝ) ≤ M := by exact_mod_cast hM
        refine add_le_add (sum_le_sum fun l _ => ?_) ?_
        · rw [chance_bad (R := R) l l.2.le, mul_add, mul_left_comm, pw, mul_one, mul_one]
          have := pow_le_one₀ (n := (l : ℕ)) (by positivity : (0 : ℝ) ≤ 1 / R) h1
          linarith
        · rw [chance_bad (R := R) m le_rfl, mul_left_comm, pw, mul_one]
    _ = M * (2 * m + 1) := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

/-! #### Counting -/

/-- **Many agents are needed.** `2 h` levels of `b` names each, so `K = 2 h b` skills; the type of a skill settles its course, practice never harms, the types are independent.
The priors differ only in which name of each level is the one that can be good. A library, whose members may draw lots `s`, with a member within a factor `C` of every agent for each such prior, has at least `(b / (24 C)) ^ h` members.
An allowance `A` on top of the factor does not help, if every course is at least `A` long: `M ≥ A`. -/
theorem many {h C M : ℕ} (hh : 0 < h) (hC : 0 < C) (hM : 1 ≤ M) {A : ℝ} (hA : A ≤ M) {L S : Type*} [Fintype L] [Fintype S] (lot : L → S → ℝ) (h0 : ∀ l s, 0 ≤ lot l s) (h1 : ∀ l, ∑ s, lot l s = 1)
    (g : L → S → List ((Fin (2 * h) × β) × ℝ) → Fin (2 * h) × β)
    (near : ∀ x : Fin (2 * h) → β, ∃ l, ∀ τ, ∑ s, lot l s * cost M (6 * C + 1) x (g l s) ≤ C * cost M (6 * C + 1) x τ + A) :
    (Fintype.card β : ℝ) ^ h ≤ (24 * C) ^ h * Fintype.card L := by
  have : NeZero (2 * h) := ⟨by omega⟩
  set R := 6 * C + 1 with hRdef
  have hR : 1 ≤ R := by omega
  have hC0 : (0 : ℝ) < C := by exact_mod_cast hC
  have hM0 : (0 : ℝ) < M := by exact_mod_cast hM
  have hh1 : (1 : ℝ) ≤ h := by exact_mod_cast hh
  have hRR : (R : ℝ) - 1 = 6 * C := by rw [hRdef]; push_cast; ring
  rcases isEmpty_or_nonempty β with hβ | hβ
  · rw [Fintype.card_eq_zero, Nat.cast_zero, zero_pow hh.ne']; positivity
  set b : ℝ := (Fintype.card β : ℝ) with hb
  have hb0 : 0 < b := by rw [hb]; exact_mod_cast Fintype.card_pos
  -- each hit counts with a factor `z`
  set z : ℝ := 1 + b / (6 * C) with hz
  have hz1 : 1 ≤ z := le_add_of_nonneg_right (by positivity)
  have hz0 : 0 < z := by linarith
  let hits : L → S → (Fin (2 * h) → β) → ℕ := fun l s x => (univ.filter fun j => x j ∈ heavy M R (g l s) j).card
  have total : ∀ l s, ∑ x : Fin (2 * h) → β, z ^ hits l s x ≤ (2 * b) ^ (2 * h) := fun l s => by
    have e : ∀ x : Fin (2 * h) → β, z ^ hits l s x = ∏ j, if x j ∈ heavy M R (g l s) j then z else 1 := fun x => by
      rw [prod_ite, prod_const, prod_const_one, mul_one]
    have p := Finset.prod_univ_sum (fun _ : Fin (2 * h) => (univ : Finset β)) fun j y => if y ∈ heavy M R (g l s) j then z else 1
    rw [Fintype.piFinset_univ] at p
    rw [sum_congr rfl fun x _ => e x, ← p]
    calc _ ≤ ∏ _j : Fin (2 * h), 2 * b := prod_le_prod₀ (fun j _ => sum_nonneg fun y _ => by split_ifs <;> linarith) fun j _ => ?_
      _ = _ := by rw [prod_const, card_univ, Fintype.card_fin]
    have h2 : ∀ y, (if y ∈ heavy M R (g l s) j then z else 1) = 1 + if y ∈ heavy M R (g l s) j then b / (6 * C) else 0 := fun y => by split_ifs <;> simp [hz]
    have h3 : ((heavy M R (g l s) j).card : ℝ) ≤ 6 * C := by
      have := heavy_card (M := M) hR (g l s) j
      have h4 : R - 1 = 6 * C := by omega
      rw [h4] at this; exact_mod_cast this
    rw [sum_congr rfl fun y _ => h2 y, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one, ← sum_filter, sum_const, nsmul_eq_mul, filter_mem_eq_inter, univ_inter]
    have h5 : ((heavy M R (g l s) j).card : ℝ) * (b / (6 * C)) ≤ 6 * C * (b / (6 * C)) := by gcongr
    have h6 : 6 * (C : ℝ) * (b / (6 * C)) = b := by field_simp
    linarith
  -- a near-Bayes member hits half the levels on average
  have half : ∀ x : Fin (2 * h) → β, ∃ l, z ^ h ≤ ∑ s, lot l s * z ^ hits l s x := fun x => by
    obtain ⟨l, hl⟩ := near x
    refine ⟨l, ?_⟩
    have c1 : ∀ s, M * (6 * C) * (2 * h - (hits l s x : ℝ)) ≤ cost M R x (g l s) := fun s => by
      have h2 := cost_ge (M := M) hR x (g l s)
      have h3 : (univ.filter fun j => x j ∉ heavy M R (g l s) j).card = 2 * h - hits l s x := by
        have := card_filter_add_card_filter_not (s := (univ : Finset (Fin (2 * h)))) fun j => x j ∈ heavy M R (g l s) j
        rw [card_univ, Fintype.card_fin] at this
        change hits l s x + _ = _ at this; omega
      have h4 : hits l s x ≤ 2 * h := (card_le_univ _).trans (Fintype.card_fin _).le
      rw [h3, hRR, Nat.cast_sub h4] at h2; push_cast at h2; exact h2
    have c2 : ∑ s, lot l s * (M * (6 * C) * (2 * h - (hits l s x : ℝ))) ≤ M * (6 * C) * h := by
      refine (sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (c1 s) (h0 l s)).trans ((hl (keyed M R x)).trans ?_)
      have h2 := mul_le_mul_of_nonneg_left (cost_keyed hM hR x) hC0.le
      push_cast at h2
      -- `C (4 h + 1) + 1 ≤ 6 C h`
      have h3 : (C : ℝ) * (2 * (2 * h) + 1) + 1 ≤ 6 * C * h := by
        have h4 : (1 : ℝ) ≤ C := by exact_mod_cast hC
        have h5 := mul_le_mul_of_nonneg_left hh1 hC0.le
        linarith
      have h5 := mul_le_mul_of_nonneg_left h3 hM0.le
      linarith
    have c3 : (h : ℝ) ≤ ∑ s, lot l s * (hits l s x : ℝ) := by
      have e : ∑ s, lot l s * (M * (6 * C) * (2 * h - (hits l s x : ℝ))) = M * (6 * C) * (2 * h * ∑ s, lot l s - ∑ s, lot l s * (hits l s x : ℝ)) := by
        rw [mul_sum, ← sum_sub_distrib, mul_sum]; exact sum_congr rfl fun s _ => by ring
      rw [e, h1, mul_one] at c2
      have : 2 * (h : ℝ) - ∑ s, lot l s * (hits l s x : ℝ) ≤ h := by
        refine le_of_mul_le_mul_left ?_ (by positivity : (0 : ℝ) < M * (6 * C)); linarith
      linarith
    -- the tangent of `n ↦ z ^ n` at `h`
    have tan : ∀ n : ℕ, z ^ h * (1 + ((n : ℝ) - h) * Real.log z) ≤ z ^ n := fun n => by
      have h2 : ∀ k : ℕ, z ^ k = Real.exp (k * Real.log z) := fun k => by rw [mul_comm, Real.exp_mul, Real.exp_log hz0, Real.rpow_natCast]
      have h3 := Real.add_one_le_exp (((n : ℝ) - h) * Real.log z)
      calc _ ≤ z ^ h * Real.exp (((n : ℝ) - h) * Real.log z) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
        _ = z ^ n := by rw [h2, h2, ← Real.exp_add]; congr 1; ring
    calc z ^ h ≤ z ^ h * (1 + (∑ s, lot l s * (hits l s x : ℝ) - h) * Real.log z) :=
          le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right (mul_nonneg (by linarith) (Real.log_nonneg hz1)))
      _ = ∑ s, lot l s * (z ^ h * (1 + ((hits l s x : ℝ) - h) * Real.log z)) := by
          have e : ∀ s, lot l s * (z ^ h * (1 + ((hits l s x : ℝ) - h) * Real.log z)) = lot l s * (z ^ h * (1 - h * Real.log z)) + lot l s * (hits l s x : ℝ) * (z ^ h * Real.log z) := fun s => by ring
          rw [sum_congr rfl fun s _ => e s, sum_add_distrib, ← sum_mul, ← sum_mul, h1]; ring
      _ ≤ _ := sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (tan _) (h0 l s)
  have count : b ^ (2 * h) * z ^ h ≤ Fintype.card L * (2 * b) ^ (2 * h) := by
    calc b ^ (2 * h) * z ^ h = ∑ _x : Fin (2 * h) → β, z ^ h := by
          rw [sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul]; push_cast; rfl
      _ ≤ ∑ x, ∑ l, ∑ s, lot l s * z ^ hits l s x := sum_le_sum fun x _ => by
          obtain ⟨l, hl⟩ := half x
          exact hl.trans (single_le_sum (f := fun l => ∑ s, lot l s * z ^ hits l s x) (fun l _ => sum_nonneg fun s _ => mul_nonneg (h0 l s) (by positivity)) (mem_univ l))
      _ = ∑ l, ∑ s, lot l s * ∑ x, z ^ hits l s x := by
          rw [sum_comm]; refine sum_congr rfl fun l _ => ?_
          rw [sum_comm]; exact sum_congr rfl fun s _ => by rw [mul_sum]
      _ ≤ ∑ l, ∑ s, lot l s * (2 * b) ^ (2 * h) := sum_le_sum fun l _ => sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (total l s) (h0 l s)
      _ = _ := by rw [sum_congr rfl fun l _ => by rw [← sum_mul, h1, one_mul], sum_const, card_univ, nsmul_eq_mul]
  have hzb : (b / (6 * C)) ^ h ≤ z ^ h := pow_le_pow_left₀ (by positivity) (by rw [hz]; linarith) h
  have e1 : (2 * b) ^ (2 * h) = b ^ (2 * h) * 4 ^ h := by rw [mul_pow, mul_comm, pow_mul 2 2 h]; norm_num
  have h2 : (b / (6 * C)) ^ h ≤ Fintype.card L * 4 ^ h := by
    refine hzb.trans (le_of_mul_le_mul_left ?_ (by positivity : (0 : ℝ) < b ^ (2 * h)))
    rw [e1] at count; linarith
  calc b ^ h = (b / (6 * C)) ^ h * (6 * C) ^ h := by rw [← mul_pow, div_mul_cancel₀ _ (by positivity)]
    _ ≤ Fintype.card L * 4 ^ h * (6 * C) ^ h := by gcongr
    _ = _ := by rw [mul_assoc, ← mul_pow, mul_comm]; congr 2; ring

/-- With `48 C` names per level: `K = 96 C h` skills, at least `2 ^ h` agents, so exponentially many in `K / C`. Life is `M (6 C + 1) ^ (2 h)` practices long. -/
theorem many_exp {h C M : ℕ} (hh : 0 < h) (hC : 0 < C) (hM : 1 ≤ M) {A : ℝ} (hA : A ≤ M) {L S : Type*} [Fintype L] [Fintype S] (lot : L → S → ℝ) (h0 : ∀ l s, 0 ≤ lot l s) (h1 : ∀ l, ∑ s, lot l s = 1)
    (g : L → S → List ((Fin (2 * h) × Fin (48 * C)) × ℝ) → Fin (2 * h) × Fin (48 * C))
    (near : ∀ x : Fin (2 * h) → Fin (48 * C), ∃ l, ∀ τ, ∑ s, lot l s * cost M (6 * C + 1) x (g l s) ≤ C * cost M (6 * C + 1) x τ + A) :
    2 ^ h ≤ Fintype.card L := by
  have h2 := many hh hC hM hA lot h0 h1 g near
  have hC0 : (0 : ℝ) < C := by exact_mod_cast hC
  rw [Fintype.card_fin] at h2; push_cast at h2
  rw [show (48 : ℝ) * C = 24 * C * 2 by ring, mul_pow] at h2
  exact_mod_cast le_of_mul_le_mul_left h2 (by positivity)
end Many
end Keys

/-! ### Outcomes whose meaning the library does not know, and saved weights -/
/-- Jensen for `n ↦ z ^ n`. -/
lemma pow_mean {S : Type*} [Fintype S] {p : S → ℝ} (h0 : ∀ s, 0 ≤ p s) (h1 : ∑ s, p s = 1) {z : ℝ} (hz : 1 ≤ z) (n : S → ℕ) {h : ℕ} (hn : (h : ℝ) ≤ ∑ s, p s * n s) :
    z ^ h ≤ ∑ s, p s * z ^ n s := by
  have hz0 : 0 < z := by linarith
  have tan : ∀ n : ℕ, z ^ h * (1 + ((n : ℝ) - h) * Real.log z) ≤ z ^ n := fun n => by
    have h2 : ∀ k : ℕ, z ^ k = Real.exp (k * Real.log z) := fun k => by rw [mul_comm, Real.exp_mul, Real.exp_log hz0, Real.rpow_natCast]
    have h3 := Real.add_one_le_exp (((n : ℝ) - h) * Real.log z)
    calc _ ≤ z ^ h * Real.exp (((n : ℝ) - h) * Real.log z) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      _ = z ^ n := by rw [h2, h2, ← Real.exp_add]; congr 1; ring
  calc z ^ h ≤ z ^ h * (1 + (∑ s, p s * (n s : ℝ) - h) * Real.log z) :=
        le_mul_of_one_le_right (by positivity) (le_add_of_nonneg_right (mul_nonneg (by linarith) (Real.log_nonneg hz)))
    _ = ∑ s, p s * (z ^ h * (1 + ((n s : ℝ) - h) * Real.log z)) := by
        have e : ∀ s, p s * (z ^ h * (1 + ((n s : ℝ) - h) * Real.log z)) = p s * (z ^ h * (1 - h * Real.log z)) + p s * (n s : ℝ) * (z ^ h * Real.log z) := fun s => by ring
        rw [sum_congr rfl fun s _ => e s, sum_add_distrib, ← sum_mul, ← sum_mul, h1]; ring
    _ ≤ _ := sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (tan _) (h0 s)

namespace Signs
variable {U : Type*} [Fintype U]

/-- Two skills. Skill `false` shows its type, a label `u`, from its first practice on. It loses 1 for `M` practices, and then nothing if `a u`. Skill `true` loses 1 for `2 M` practices, then nothing. -/
noncomputable def loss (M : ℕ) (a : U → Bool) (i : Bool) (k : ℕ) (u : U) : ℝ := if (i = false ∧ a u = true ∧ M ≤ k) ∨ (i = true ∧ 2 * M ≤ k) then 0 else 1
def label (i : Bool) (u : U) : Option U := if i then none else some u
noncomputable def shows (M : ℕ) (a : U → Bool) (i : Bool) (k : ℕ) (u : U) : Option U × ℝ := (label i u, loss M a i k u)

/-- What is lost in a life of `3 M` practices, summed over the labels, which are equally likely. -/
noncomputable def cost (M : ℕ) (a : U → Bool) (σ : List (Bool × (Option U × ℝ)) → Bool) : ℝ := ∑ u, ∑ t ∈ range (3 * M), paid (shows M a) (loss M a) σ u t

noncomputable def dark (σ : List (Bool × (Option U × ℝ)) → Bool) (u : U) (t : ℕ) : List (Bool × (Option U × ℝ)) := hist (fun i _ (_ : Unit) => (label i u, (1 : ℝ))) σ () t

variable {M : ℕ} {a : U → Bool} {σ : List (Bool × (Option U × ℝ)) → Bool} {u : U}

lemma loss_nonneg (i : Bool) (k : ℕ) (u : U) : 0 ≤ loss M a i k u := by unfold loss; split_ifs <;> norm_num

lemma dark_tries (t : ℕ) : tries false (dark σ u t) + tries true (dark σ u t) = t := by
  have h := sum_tries (I := Bool) (H := dark σ u t)
  have h2 : (dark σ u t).length = t := hist_length t
  rw [Fintype.sum_bool, h2] at h; omega

lemma dark_eq (t : ℕ) (h1 : a u = true → tries false (dark σ u t) ≤ M) (h2 : tries true (dark σ u t) ≤ 2 * M) :
    hist (shows M a) σ u t = dark σ u t ∧ ∀ s < t, paid (shows M a) (loss M a) σ u s = 1 := by
  induction t with
  | zero => exact ⟨rfl, fun s hs => absurd hs (Nat.not_lt_zero s)⟩
  | succ t ih =>
    have up : ∀ i, tries i (dark σ u t) ≤ tries i (dark σ u (t + 1)) := fun i => tries_mono i (Nat.le_succ t)
    obtain ⟨h3, h4⟩ := ih (fun h => (up _).trans (h1 h)) ((up _).trans h2)
    have h5 : tries (σ (dark σ u t)) (dark σ u (t + 1)) = tries (σ (dark σ u t)) (dark σ u t) + 1 := by unfold dark; rw [tries_step, ite_eq_left rfl]
    have e : loss M a (σ (dark σ u t)) (tries (σ (dark σ u t)) (dark σ u t)) u = 1 := by
      rw [loss, ite_eq_right]
      rintro (⟨b, c, d⟩ | ⟨b, d⟩)
      · have := h1 c; rw [b] at h5 d; omega
      · rw [b] at h5 d; omega
    refine ⟨?_, fun s hs => ?_⟩
    · unfold dark; simp only [hist]; rw [h3, shows, e]; rfl
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hs with h' | rfl
      · exact h4 s h'
      · rw [paid, h3, e]

/-- The agent stays with the skill that showed `u`. -/
noncomputable def stays (M : ℕ) (σ : List (Bool × (Option U × ℝ)) → Bool) (u : U) : Bool := decide (M < tries false (dark σ u (2 * M)))

lemma cost_ge (a : U → Bool) (σ : List (Bool × (Option U × ℝ)) → Bool) (u : U) :
    (if a u = true then (M : ℝ) else 2 * M) + (if a u = stays M σ u then 0 else (M : ℝ)) ≤ ∑ t ∈ range (3 * M), paid (shows M a) (loss M a) σ u t := by
  have low : ∀ t ≤ 3 * M, (a u = true → tries false (dark σ u t) ≤ M) → tries true (dark σ u t) ≤ 2 * M → (t : ℝ) ≤ ∑ t ∈ range (3 * M), paid (shows M a) (loss M a) σ u t := fun t ht h1 h2 => by
    calc (t : ℝ) = ∑ s ∈ range t, paid (shows M a) (loss M a) σ u s := by
          rw [sum_congr rfl fun s hs => (dark_eq t h1 h2).2 s (mem_range.1 hs), sum_const, card_range, nsmul_eq_mul, mul_one]
      _ ≤ _ := sum_le_sum_of_subset_of_nonneg (range_mono ht) fun _ _ _ => loss_nonneg _ _ _
  have t1 := dark_tries (σ := σ) (u := u) M
  have t2 := dark_tries (σ := σ) (u := u) (2 * M)
  have t3 := dark_tries (σ := σ) (u := u) (3 * M)
  have m3 : tries false (dark σ u (2 * M)) ≤ tries false (dark σ u (3 * M)) := tries_mono false (by omega)
  by_cases ha : a u = true
  · by_cases hs : M < tries false (dark σ u (2 * M))
    · have := low M (by omega) (fun _ => by omega) (by omega)
      rw [ite_eq_left ha, ite_eq_left (by rw [ha, stays, decide_eq_true hs]), add_zero]; exact this
    · have := low (2 * M) (by omega) (fun _ => not_lt.1 hs) (by omega)
      rw [ite_eq_left ha, ite_eq_right (by rw [ha, stays, decide_eq_false hs]; exact Bool.noConfusion)]; push_cast at this; linarith
  · have hf : a u = false := by simpa using ha
    by_cases hs : M < tries false (dark σ u (2 * M))
    · have := low (3 * M) le_rfl (fun h => absurd h ha) (by omega)
      rw [ite_eq_right ha, ite_eq_right (by rw [hf, stays, decide_eq_true hs]; exact Bool.noConfusion)]; push_cast at this; linarith
    · have := low (2 * M) (by omega) (fun h => absurd h ha) (by omega)
      rw [ite_eq_right ha, ite_eq_left (by rw [hf, stays, decide_eq_false hs]), add_zero]; push_cast at this; exact this

/-- The agent that knows what the labels mean. -/
noncomputable def reader (a : U → Bool) (H : List (Bool × (Option U × ℝ))) : Bool := decide (H ≠ [] ∧ ¬ ∃ e ∈ H, ∃ v, a v = true ∧ e.2.1 = some v)

lemma cost_reader (a : U → Bool) (u : U) : ∑ t ∈ range (3 * M), paid (shows M a) (loss M a) (reader a) u t ≤ (if a u = true then (M : ℝ) else 2 * M) + 1 := by
  by_cases ha : a u = true
  · have h : ∀ t, reader a (hist (shows M a) (reader a) u t) = false ∧ tries false (hist (shows M a) (reader a) u t) = t := fun t => by
      induction t with
      | zero => exact ⟨by simp [reader, hist], rfl⟩
      | succ t ih =>
        refine ⟨?_, by rw [tries_step, ite_eq_left ih.1, ih.2]⟩
        unfold reader
        refine decide_eq_false fun hc => hc.2 ⟨_, List.mem_cons_self, u, ha, ?_⟩
        change label (reader a (hist (shows M a) (reader a) u t)) u = some u
        rw [ih.1]; rfl
    have e : ∀ t, paid (shows M a) (loss M a) (reader a) u t = if t < M then (1 : ℝ) else 0 := fun t => by
      rw [paid, (h t).1, (h t).2, loss]
      by_cases ht : t < M
      · rw [ite_eq_left ht, ite_eq_right]; rintro (⟨-, -, h⟩ | ⟨h, -⟩)
        · omega
        · exact Bool.noConfusion h
      · rw [ite_eq_right ht, ite_eq_left (Or.inl ⟨rfl, ha, not_lt.1 ht⟩)]
    rw [sum_congr rfl fun t _ => e t, ← sum_filter, sum_const, nsmul_eq_mul, mul_one, ite_eq_left ha]
    have : (((range (3 * M)).filter fun t => t < M).card : ℝ) ≤ M := by
      exact_mod_cast (card_le_card (t := range M) fun t ht => mem_range.2 (mem_filter.1 ht).2).trans (card_range _).le
    linarith
  · have no : ∀ t, ¬ ∃ e ∈ hist (shows M a) (reader a) u t, ∃ v, a v = true ∧ e.2.1 = some v := fun t => by
      induction t with
      | zero => simp [hist]
      | succ t ih =>
        rintro ⟨e, he, v, hv, hev⟩
        rcases List.mem_cons.1 he with rfl | he
        · change label _ u = some v at hev
          unfold label at hev
          split_ifs at hev
          exact ha (by rw [Option.some.inj hev]; exact hv)
        · exact ih ⟨e, he, v, hv, hev⟩
    have h : ∀ t, reader a (hist (shows M a) (reader a) u (t + 1)) = true ∧ tries true (hist (shows M a) (reader a) u (t + 1)) = t := fun t => by
      refine ⟨decide_eq_true ⟨by simp [hist], no _⟩, ?_⟩
      induction t with
      | zero => rw [tries_step, ite_eq_right (by simp [reader, hist])]; rfl
      | succ t ih =>
        have h2 : reader a (hist (shows M a) (reader a) u (t + 1)) = true := decide_eq_true ⟨by simp [hist], no _⟩
        rw [tries_step, ih, ite_eq_left h2]
    have e : ∀ t, paid (shows M a) (loss M a) (reader a) u (t + 1) = if t < 2 * M then (1 : ℝ) else 0 := fun t => by
      rw [paid, (h t).1, (h t).2, loss]
      by_cases ht : t < 2 * M
      · rw [ite_eq_left ht, ite_eq_right]; rintro (⟨h, -⟩ | ⟨-, h⟩)
        · exact Bool.noConfusion h
        · omega
      · rw [ite_eq_right ht, ite_eq_left (Or.inr ⟨rfl, not_lt.1 ht⟩)]
    refine (sum_le_sum_of_subset_of_nonneg (range_mono (show 3 * M ≤ 3 * M + 1 from Nat.le_succ _)) fun _ _ _ => loss_nonneg _ _ _).trans ?_
    refine (le_of_eq (sum_range_succ' (fun t => paid (shows M a) (loss M a) (reader a) u t) (3 * M))).trans ?_
    rw [sum_congr rfl fun t _ => e t, ← sum_filter, sum_const, nsmul_eq_mul, mul_one, ite_eq_right ha]
    have h1 : (((range (3 * M)).filter fun t => t < 2 * M).card : ℝ) ≤ 2 * M := by
      exact_mod_cast (card_le_card (t := range (2 * M)) fun t ht => mem_range.2 (mem_filter.1 ht).2).trans (card_range _).le
    have h2 : paid (shows M a) (loss M a) (reader a) u 0 ≤ 1 := by unfold paid loss; split_ifs <;> norm_num
    linarith

/-- **Two skills already need many agents, if the library is built before it is known what outcomes mean.** One skill shows one of `8 n` equally likely labels; `a` says after which labels it is worth staying.
For each `a` the courses are certain given the label, practice never harms, and the skills are independent. To be within a factor `9 / 8` of every agent for each `a` takes `(5 / 4) ^ n` agents, lots or not. -/
theorem many {n : ℕ} (hU : Fintype.card U = 8 * n) (hM : 9 ≤ M) {L S : Type*} [Fintype L] [Fintype S] (lot : L → S → ℝ) (h0 : ∀ l s, 0 ≤ lot l s) (h1 : ∀ l, ∑ s, lot l s = 1)
    (g : L → S → List (Bool × (Option U × ℝ)) → Bool) (near : ∀ a : U → Bool, ∃ l, ∀ τ, ∑ s, lot l s * cost M a (g l s) ≤ 9 / 8 * cost M a τ) :
    (5 / 4 : ℝ) ^ n ≤ Fintype.card L := by
  have hM' : (9 : ℝ) ≤ M := by exact_mod_cast hM
  have hU' : (Fintype.card U : ℝ) = 8 * n := by exact_mod_cast hU
  let hits : L → S → (U → Bool) → ℕ := fun l s a => (univ.filter fun u => a u = stays M (g l s) u).card
  have half : ∀ a : U → Bool, ∃ l, (5 / 3 : ℝ) ^ (5 * n) ≤ ∑ s, lot l s * (5 / 3 : ℝ) ^ hits l s a := fun a => by
    obtain ⟨l, hl⟩ := near a
    refine ⟨l, pow_mean (h0 l) (h1 l) (by norm_num) _ ?_⟩
    set V : ℝ := ∑ u, if a u = true then (M : ℝ) else 2 * M with hV
    have hV2 : V ≤ 2 * M * (8 * n) := by
      rw [← hU', hV]
      refine (sum_le_card_nsmul _ _ (2 * M : ℝ) fun u _ => by split_ifs <;> linarith).trans (le_of_eq ?_)
      rw [card_univ, nsmul_eq_mul, mul_comm]
    have c1 : ∀ s, V + M * (8 * n - (hits l s a : ℝ)) ≤ cost M a (g l s) := fun s => by
      refine le_trans (le_of_eq ?_) (sum_le_sum fun u _ => cost_ge (M := M) a (g l s) u)
      rw [sum_add_distrib, ← hV]; congr 1
      have h2 : ∀ u, (if a u = stays M (g l s) u then (0 : ℝ) else M) = M - if a u = stays M (g l s) u then (M : ℝ) else 0 := fun u => by split_ifs <;> ring
      rw [sum_congr rfl fun u _ => h2 u, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, hU', ← sum_filter, sum_const, nsmul_eq_mul]
      ring
    have c2 : cost M a (reader a) ≤ V + 8 * n := by
      refine (sum_le_sum fun u _ => cost_reader (M := M) a u).trans (le_of_eq ?_)
      rw [sum_add_distrib, ← hV, sum_const, card_univ, nsmul_eq_mul, hU', mul_one]
    have c3 : V + M * (8 * n - ∑ s, lot l s * (hits l s a : ℝ)) ≤ 9 / 8 * (V + 8 * n) := by
      refine le_trans (le_of_eq ?_) ((sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (c1 s) (h0 l s)).trans ((hl _).trans (mul_le_mul_of_nonneg_left c2 (by norm_num))))
      have e : ∀ s, lot l s * (V + M * (8 * n - (hits l s a : ℝ))) = lot l s * (V + M * (8 * n)) - M * (lot l s * (hits l s a : ℝ)) := fun s => by ring
      rw [sum_congr rfl fun s _ => e s, sum_sub_distrib, ← sum_mul, h1, ← mul_sum]; ring
    have c4 : (M : ℝ) * (5 * n) ≤ M * ∑ s, lot l s * (hits l s a : ℝ) := by
      have : (9 : ℝ) * n ≤ M * n := mul_le_mul_of_nonneg_right hM' (Nat.cast_nonneg _)
      linarith
    push_cast
    exact le_of_mul_le_mul_left c4 (by linarith)
  have total : ∀ l s, ∑ a : U → Bool, (5 / 3 : ℝ) ^ hits l s a = (8 / 3) ^ (8 * n) := fun l s => by
    have e : ∀ a : U → Bool, (5 / 3 : ℝ) ^ hits l s a = ∏ u, if a u = stays M (g l s) u then (5 / 3 : ℝ) else 1 := fun a => by rw [prod_ite, prod_const, prod_const_one, mul_one]
    have p := Finset.prod_univ_sum (fun _ : U => (univ : Finset Bool)) fun u b => if b = stays M (g l s) u then (5 / 3 : ℝ) else 1
    rw [Fintype.piFinset_univ] at p
    rw [sum_congr rfl fun a _ => e a, ← p, ← hU]
    have h2 : ∀ u, ∑ b : Bool, (if b = stays M (g l s) u then (5 / 3 : ℝ) else 1) = 8 / 3 := fun u => by
      rw [Fintype.sum_bool]; cases stays M (g l s) u <;> norm_num
    rw [prod_congr rfl fun u _ => h2 u, prod_const, card_univ]
  have count : (2 : ℝ) ^ (8 * n) * (5 / 3) ^ (5 * n) ≤ Fintype.card L * (8 / 3) ^ (8 * n) := by
    calc _ = ∑ _a : U → Bool, (5 / 3 : ℝ) ^ (5 * n) := by rw [sum_const, card_univ, Fintype.card_fun, hU, Fintype.card_bool, nsmul_eq_mul]; push_cast; rfl
      _ ≤ ∑ a, ∑ l, ∑ s, lot l s * (5 / 3 : ℝ) ^ hits l s a := sum_le_sum fun a _ => by
          obtain ⟨l, hl⟩ := half a
          exact hl.trans (single_le_sum (f := fun l => ∑ s, lot l s * (5 / 3 : ℝ) ^ hits l s a) (fun l _ => sum_nonneg fun s _ => mul_nonneg (h0 l s) (by positivity)) (mem_univ l))
      _ = ∑ l, ∑ s, lot l s * ∑ a, (5 / 3 : ℝ) ^ hits l s a := by
          rw [sum_comm]; refine sum_congr rfl fun l _ => ?_
          rw [sum_comm]; exact sum_congr rfl fun s _ => by rw [mul_sum]
      _ = _ := by simp only [total]; rw [sum_congr rfl fun l _ => by rw [← sum_mul, h1, one_mul], sum_const, card_univ, nsmul_eq_mul]
  have e1 : (5 / 4 : ℝ) ^ n * (8 / 3) ^ (8 * n) ≤ 2 ^ (8 * n) * (5 / 3) ^ (5 * n) := by
    rw [pow_mul, pow_mul, pow_mul, ← mul_pow, ← mul_pow]; exact pow_le_pow_left₀ (by norm_num) (by norm_num) n
  exact le_of_mul_le_mul_right (e1.trans count) (by positivity)
end Signs

/-- **Saved weights.** Known courses, harmful or not. `v i k`: how often skill `i` is practised from stage `k`; to be at stage `k` all earlier stages were passed at least once. Going straight to one stage of one skill
and practising from there for the rest of life loses no more. So `K N` agents do for all known courses. -/
theorem restore {I : Type*} [Fintype I] (l : I → ℕ → ℝ) (N : ℕ) (hN : 0 < N) (v : I → ℕ → ℕ) (hv : ∑ i, ∑ k ∈ range N, v i k = N) (pass : ∀ i k, k < N → 0 < v i k → ∀ j < k, 0 < v i j) :
    ∃ i, ∃ s < N, ∑ k ∈ range s, l i k + (N - s : ℝ) * l i s ≤ ∑ i, ∑ k ∈ range N, v i k * l i k := by
  let P : Finset (I × ℕ) := (univ ×ˢ range N).filter fun p => 0 < v p.1 p.2
  have tot : ∑ p ∈ univ ×ˢ range N, v p.1 p.2 = N := by rw [sum_product]; exact hv
  have hP : P.Nonempty := by
    by_contra h
    have h2 : ∑ p ∈ (univ : Finset I) ×ˢ range N, v p.1 p.2 = 0 := sum_eq_zero fun p hp => by
      by_contra h3; exact h ⟨p, mem_filter.2 ⟨hp, Nat.pos_of_ne_zero h3⟩⟩
    omega
  obtain ⟨⟨i, s⟩, hp, hmin⟩ := exists_min_image P (fun p => l p.1 p.2) hP
  obtain ⟨hp1, hp2⟩ := mem_filter.1 hp
  have hs : s < N := mem_range.1 (mem_product.1 hp1).2
  refine ⟨i, s, hs, ?_⟩
  -- compare each visit with the cheapest stage visited, apart from one pass through the earlier stages
  let w : I × ℕ → ℝ := fun p => if p.1 = i ∧ p.2 < s then 1 else 0
  have h1 : ∀ p ∈ (univ : Finset I) ×ˢ range N, w p * l p.1 p.2 + ((v p.1 p.2 : ℝ) - w p) * l i s ≤ v p.1 p.2 * l p.1 p.2 := fun p hp' => by
    by_cases hz : 0 < v p.1 p.2
    · have h2 := hmin p (mem_filter.2 ⟨hp', hz⟩)
      have h3 : w p ≤ v p.1 p.2 := by
        have : (1 : ℝ) ≤ v p.1 p.2 := by exact_mod_cast hz
        simp only [w]; split_ifs <;> linarith
      nlinarith [mul_nonneg (sub_nonneg.2 h3) (sub_nonneg.2 h2)]
    · have h2 : w p = 0 := ite_eq_right fun h => hz (by rw [h.1]; exact pass i s hs hp2 _ h.2)
      have h3 : v p.1 p.2 = 0 := by omega
      rw [h2, h3]; simp
  have h2 : ∀ g : I → ℕ → ℝ, ∑ p ∈ (univ : Finset I) ×ˢ range N, w p * g p.1 p.2 = ∑ k ∈ range s, g i k := fun g => by
    rw [sum_product, sum_eq_single i (fun j _ hj => sum_eq_zero fun k _ => by simp [w, hj]) (fun h => absurd (mem_univ i) h)]
    rw [← sum_subset (range_mono hs.le) fun k _ hk => by simp only [w]; rw [ite_eq_right (fun h => hk (mem_range.2 h.2)), zero_mul]]
    exact sum_congr rfl fun k hk => by simp only [w]; rw [ite_eq_left ⟨trivial, mem_range.1 hk⟩, one_mul]
  have h3 : ∑ p ∈ (univ : Finset I) ×ˢ range N, w p = s := by simpa using h2 fun _ _ => 1
  have h4 : ∑ p ∈ (univ : Finset I) ×ˢ range N, (v p.1 p.2 : ℝ) = N := by exact_mod_cast tot
  have h5 := sum_le_sum h1
  rw [sum_add_distrib, h2 l, ← sum_mul, sum_sub_distrib, h3, h4, sum_product] at h5
  exact h5
end Library
end Practice
end Bamdp
#print axioms Bamdp.Practice.Library.one_for_all
#print axioms Bamdp.Practice.Library.one_for_all_priors
#print axioms Bamdp.Practice.Library.lots_no_help
#print axioms Bamdp.Practice.Library.harm_needs_all
#print axioms Bamdp.Practice.Library.harm_each
#print axioms Bamdp.Practice.Library.stay
#print axioms Bamdp.Practice.Library.Keys.cost_ge
#print axioms Bamdp.Practice.Library.Keys.cost_keyed
#print axioms Bamdp.Practice.Library.Keys.many
#print axioms Bamdp.Practice.Library.Keys.many_exp
#print axioms Bamdp.Practice.Library.Signs.many
#print axioms Bamdp.Practice.Library.restore
