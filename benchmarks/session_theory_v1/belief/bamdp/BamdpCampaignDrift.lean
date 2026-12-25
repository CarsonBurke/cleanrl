import BamdpCampaignLoss

/-!
# Campaigns when skills change each other's losses

The bound of `campaign_ratio` with a factor `l` more, if practice of other skills raises a skill's loss at most `l`-fold (`Drift`). What practice shows still depends on the skill's own count.
`wreck`: no constant when practice of one skill can spoil the others. The sure way loses 3 in each of two cases, the rule of least price at least `(N - 1) V` in one of them.
-/

/-! `campaign_ratio` when the loss `f i H` of a practice depends on everything done before, other skills included. -/
open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Linked

section Campaign
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

/-- A campaign: which skill to practise after which history, or to stop. It may go through several skills and depends on all that was seen. -/
abbrev Campaign (I O : Type*) := List (I × O) → Option I

/-- Expected loss of campaign `π` from history `H` until it stops or `n` episodes are over, on the worlds that fit `H`. -/
noncomputable def cost (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → List (I × O) → Ω → ℝ≥0∞) (π : Campaign I O) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => match π H with
    | none => 0
    | some i => ∫⁻ ω in {ω | fits y ω H}, f i H ω ∂μ + ∑' o, cost μ y f π n ((i, o) :: H)

/-- Measure of the worlds that fit `H` and in which `π` is still going after `n` episodes. -/
noncomputable def lasts (μ : Measure Ω) (y : I → ℕ → Ω → O) (π : Campaign I O) : ℕ → List (I × O) → ℝ≥0∞
  | 0, H => μ {ω | fits y ω H}
  | n + 1, H => match π H with
    | none => 0
    | some i => ∑' o, lasts μ y π n ((i, o) :: H)

/-- The campaign in force after `H`, if after every history at which a campaign stops the one that `P` names is started. -/
noncomputable def inForce (P : List (I × O) → Campaign I O) : List (I × O) → Campaign I O
  | [] => P []
  | e :: H => if inForce P H (e :: H) = none then P (e :: H) else inForce P H

/-- The agent that runs these campaigns one after another. -/
noncomputable def runs (i0 : I) (P : List (I × O) → Campaign I O) (H : List (I × O)) : I := (inForce P H H).getD i0

/-- `P` names, within a factor `ρ`, a campaign of the library with the least price: expected loss divided by the chance that it carries the life to its end, episode `N`. -/
structure Greedy (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → List (I × O) → Ω → ℝ≥0∞) (N : ℕ) (Lib : Set (Campaign I O)) (ρ : ℝ≥0∞) (P : List (I × O) → Campaign I O) : Prop where
  starts : ∀ H, P H H ≠ none
  ends : ∀ H, H.length < N → μ {ω | fits y ω H} ≠ 0 → lasts μ y (P H) (N - H.length) H ≠ 0
  best : ∀ H, H.length < N → ∀ π ∈ Lib, cost μ y f (P H) (N - H.length) H * lasts μ y π (N - H.length) H ≤ ρ * (cost μ y f π (N - H.length) H * lasts μ y (P H) (N - H.length) H)

/-- What the next practice of a skill loses is known beforehand. -/
def Foreseen (y : I → ℕ → Ω → O) (f : I → List (I × O) → Ω → ℝ≥0∞) : Prop :=
  ∀ H i ω ω', fits y ω H → fits y ω' H → f i H ω = f i H ω'

variable {μ : Measure Ω} {y : I → ℕ → Ω → O} {f : I → List (I × O) → Ω → ℝ≥0∞}

/-! #### Replaying another agent up to a budget -/

/-- The episode of `σ`'s play in world `ω` at which it first needs a practice that `G` does not contain. -/
noncomputable def fresh (y : I → ℕ → Ω → O) (σ : List (I × O) → I) (G : List (I × O)) (ω : Ω) : ℕ :=
  sInf {t | tries (σ (hist y σ ω t)) G ≤ tries (σ (hist y σ ω t)) (hist y σ ω t)}

/-- Loss of `σ` before episode `t`. -/
noncomputable def spent (y : I → ℕ → Ω → O) (f : I → List (I × O) → Ω → ℝ≥0∞) (σ : List (I × O) → I) (ω : Ω) (t : ℕ) : ℝ≥0∞ := ∑ s ∈ Finset.range t, paidOn y f σ ω s

/-- Play `σ` through on what is already known, practise what it needs next, and stop when the loss of `σ` would reach the budget `c`. -/
noncomputable def replay (y : I → ℕ → Ω → O) (f : I → List (I × O) → Ω → ℝ≥0∞) (σ : List (I × O) → I) (c : ℝ≥0∞) : Campaign I O := fun G =>
  if h : ∃ ω, fits y ω G then
    if spent y f σ h.choose (fresh y σ G h.choose + 1) < c then some (σ (hist y σ h.choose (fresh y σ G h.choose))) else none
  else none

variable {σ : List (I × O) → I} {G : List (I × O)} {ω ω' : Ω} {N : ℕ}

lemma fresh_spec (hN : G.length < N) : fresh y σ G ω < N ∧
    tries (σ (hist y σ ω (fresh y σ G ω))) G ≤ tries (σ (hist y σ ω (fresh y σ G ω))) (hist y σ ω (fresh y σ G ω)) ∧
    ∀ s < fresh y σ G ω, tries (σ (hist y σ ω s)) (hist y σ ω s) < tries (σ (hist y σ ω s)) G := by
  have hex : ∃ t, t < N ∧ tries (σ (hist y σ ω t)) G ≤ tries (σ (hist y σ ω t)) (hist y σ ω t) := by
    obtain ⟨i, -, hi⟩ : ∃ i ∈ Finset.univ, tries i G < tries i (hist y σ ω N) :=
      Finset.exists_lt_of_sum_lt (by rw [sum_tries, sum_tries, hist_length]; exact hN)
    obtain ⟨s, hs, h1, h2⟩ := visit_of_lt hi
    exact ⟨s, hs, by rw [h1, h2]⟩
  obtain ⟨t, ht, h1⟩ := hex
  exact ⟨(Nat.sInf_le h1).trans_lt ht, Nat.sInf_mem (s := {t | tries (σ (hist y σ ω t)) G ≤ tries (σ (hist y σ ω t)) (hist y σ ω t)}) ⟨t, h1⟩,
    fun s hs => not_le.1 fun h2 => Nat.notMem_of_lt_sInf hs h2⟩

lemma fresh_eq (hN : G.length < N) : tries (σ (hist y σ ω (fresh y σ G ω))) (hist y σ ω (fresh y σ G ω)) = tries (σ (hist y σ ω (fresh y σ G ω))) G := by
  obtain ⟨-, h2, h3⟩ := fresh_spec (y := y) (σ := σ) (ω := ω) hN
  refine le_antisymm (not_lt.1 fun h4 => ?_) h2
  obtain ⟨s, hs, h5, h6⟩ := visit_of_lt h4
  have := h3 s hs; rw [h5, h6] at this; exact lt_irrefl _ this

/-- Worlds that fit `G` give the same replay. -/
lemma fresh_agree (hN : G.length < N) (h : fits y ω G) (h' : fits y ω' G) : fresh y σ G ω = fresh y σ G ω' ∧ ∀ s ≤ fresh y σ G ω, hist y σ ω s = hist y σ ω' s := by
  obtain ⟨-, h2, h3⟩ := fresh_spec (y := y) (σ := σ) (ω := ω) hN
  have h4 : ∀ s ≤ fresh y σ G ω, hist y σ ω s = hist y σ ω' s := fun s hs => hist_agree h h' fun s' hs' => h3 s' (hs'.trans_le hs)
  refine ⟨le_antisymm (not_lt.1 fun h5 => ?_) (Nat.sInf_le ?_), h4⟩
  · have h6 := (fresh_spec (y := y) (σ := σ) (ω := ω') hN).2.1
    rw [← h4 _ h5.le] at h6; exact absurd (h3 _ h5) (not_lt.2 h6)
  · change tries (σ (hist y σ ω' _)) G ≤ _; rw [← h4 _ le_rfl]; exact h2

lemma spent_agree (hf : Foreseen y f) (hN : G.length < N) (h : fits y ω G) (h' : fits y ω' G) {t : ℕ} (ht : t ≤ fresh y σ G ω + 1) :
    spent y f σ ω t = spent y f σ ω' t := by
  obtain ⟨-, h2⟩ := fresh_agree (σ := σ) hN h h'
  refine Finset.sum_congr rfl fun s hs => ?_
  have hs' := Finset.mem_range.1 hs
  have h3 := h2 s (by omega)
  rw [paidOn, paidOn, ← h3]
  exact hf _ _ ω ω' (fits_hist s) (by rw [h3]; exact fits_hist s)

/-- What the replay does, read in any world that fits. -/
lemma replay_eq (hf : Foreseen y f) (c : ℝ≥0∞) (hN : G.length < N) (h : fits y ω G) :
    replay y f σ c G = if spent y f σ ω (fresh y σ G ω + 1) < c then some (σ (hist y σ ω (fresh y σ G ω))) else none := by
  have hex : ∃ ω, fits y ω G := ⟨ω, h⟩
  obtain ⟨h1, h2⟩ := fresh_agree (σ := σ) hN hex.choose_spec h
  rw [replay, dite_eq_left hex, spent_agree hf hN hex.choose_spec h le_rfl, h2 _ le_rfl, h1]

/-- After the practice the replay asked for, `σ`'s play gets further. -/
lemma fresh_next (hN : G.length < N) {o : O} (hN' : ((σ (hist y σ ω (fresh y σ G ω)), o) :: G).length < N) :
    fresh y σ G ω + 1 ≤ fresh y σ ((σ (hist y σ ω (fresh y σ G ω)), o) :: G) ω := by
  by_contra h1
  have h2 := (fresh_spec (y := y) (σ := σ) (ω := ω) hN').2.1
  set t := fresh y σ ((σ (hist y σ ω (fresh y σ G ω)), o) :: G) ω with ht
  rcases Nat.lt_or_ge t (fresh y σ G ω) with h3 | h3
  · have h4 := (fresh_spec (y := y) (σ := σ) (ω := ω) hN).2.2 t h3
    simp only [tries] at h2; omega
  · obtain h4 : t = fresh y σ G ω := by omega
    rw [h4, fresh_eq hN] at h2; simp [tries] at h2

lemma spent_mono (ω : Ω) : Monotone (spent y f σ ω) := fun _ _ h => Finset.sum_le_sum_of_subset (Finset.range_mono h)

/-- Practice of the others raises the loss of a practice at most by the factor `l`. -/
lemma next_le_paid {l : ℝ≥0∞} (hd : Drift y f l 0) (hN : G.length < N) (h : fits y ω G) :
    f (σ (hist y σ ω (fresh y σ G ω))) G ω ≤ l * paidOn y f σ ω (fresh y σ G ω) := by
  have h1 := hd (σ (hist y σ ω (fresh y σ G ω))) G (hist y σ ω (fresh y σ G ω)) ω h (fits_hist _) (fun j => not_lt.1 fun h4 => ?_) (fresh_eq hN)
  · rwa [add_zero] at h1
  · obtain ⟨s, hs, h5, h6⟩ := visit_of_lt h4
    have := (fresh_spec (y := y) (σ := σ) (ω := ω) hN).2.2 s hs; rw [h5, h6] at this; exact lt_irrefl _ this

variable [IsFiniteMeasure μ]

/-- The replay stays within `l` times its budget. -/
lemma replay_cost {l : ℝ≥0∞} (hd : Drift y f l 0) (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (hf : Foreseen y f) (c : ℝ≥0∞) : ∀ n G, G.length + n = N →
    cost μ y f (replay y f σ c) n G ≤ ∫⁻ ω in {ω | fits y ω G}, l * (c - spent y f σ ω (fresh y σ G ω)) ∂μ
  | 0, G, _ => by simp [cost]
  | n + 1, G, hn => by
    have hN : G.length < N := by omega
    by_cases hex : ∃ ω, fits y ω G
    swap
    · rw [cost, replay, dite_eq_right hex]; exact zero_le
    obtain ⟨ω0, h0⟩ := hex
    rw [cost, replay_eq hf c hN h0]
    by_cases h1 : spent y f σ ω0 (fresh y σ G ω0 + 1) < c
    swap
    · rw [ite_eq_right h1]; exact zero_le
    rw [ite_eq_left h1]
    dsimp only
    set b := σ (hist y σ ω0 (fresh y σ G ω0)) with hb
    calc _ ≤ ∫⁻ ω in {ω | fits y ω G}, f b G ω ∂μ + ∑' o, ∫⁻ ω in {ω | fits y ω ((b, o) :: G)}, l * (c - spent y f σ ω (fresh y σ G ω + 1)) ∂μ := by
          refine add_le_add le_rfl (tsum_le_tsum fun o => ?_)
          rcases Nat.eq_zero_or_pos n with h2 | h2
          · subst h2; simp [cost]
          refine (replay_cost hd hy hfm hf c n ((b, o) :: G) (by simp; omega)).trans (setLIntegral_mono' (fits_meas hy _) fun ω hω => mul_le_mul_right (tsub_le_tsub_left (spent_mono ω ?_) _) _)
          have h3 : b = σ (hist y σ ω (fresh y σ G ω)) := by
            obtain ⟨h4, h5⟩ := fresh_agree (σ := σ) hN h0 hω.1
            rw [hb, ← h4, h5 _ le_rfl]
          have hlen : ((b, o) :: G).length < N := by simp; omega
          rw [h3] at hlen ⊢; exact fresh_next hN hlen
      _ = ∫⁻ ω in {ω | fits y ω G}, (f b G ω + l * (c - spent y f σ ω (fresh y σ G ω + 1))) ∂μ := by
          rw [split_outcome hy, ← lintegral_add_left (hfm _ _)]
      _ ≤ _ := setLIntegral_mono' (fits_meas hy _) fun ω hω => by
          obtain ⟨h4, h5⟩ := fresh_agree (σ := σ) hN h0 hω
          have h6 : f b G ω ≤ l * paidOn y f σ ω (fresh y σ G ω) := by
            have := next_le_paid (σ := σ) hd hN hω; rwa [← h5 _ h4.ge, ← h4, ← hb, h4] at this
          have h7 : spent y f σ ω (fresh y σ G ω + 1) < c := by
            rw [← h4, ← spent_agree (σ := σ) hf hN h0 hω le_rfl]; exact h1
          have h8 : spent y f σ ω (fresh y σ G ω + 1) = spent y f σ ω (fresh y σ G ω) + paidOn y f σ ω (fresh y σ G ω) := Finset.sum_range_succ _ _
          have h9 : spent y f σ ω (fresh y σ G ω) ≠ ⊤ := fun h => by rw [h8, h, top_add] at h7; exact not_top_lt h7
          refine (add_le_add h6 le_rfl).trans ?_
          rw [← mul_add]
          refine mul_le_mul_right (ENNReal.le_sub_of_add_le_left h9 ?_) _
          rw [← add_assoc, ← h8]; exact (add_tsub_cancel_of_le h7.le).le

/-- It carries the life to the end in every world where `σ` loses less than the budget. -/
lemma replay_lasts (hy : ∀ i k, Measurable (y i k)) (hf : Foreseen y f) (c : ℝ≥0∞) : ∀ n G, G.length + n = N →
    ∫⁻ ω in {ω | fits y ω G}, (if spent y f σ ω N < c then 1 else 0) ∂μ ≤ lasts μ y (replay y f σ c) n G
  | 0, G, _ => by
    rw [lasts, ← setLIntegral_one]; exact lintegral_mono fun ω => by dsimp only; split_ifs <;> simp
  | n + 1, G, hn => by
    have hN : G.length < N := by omega
    by_cases hex : ∃ ω, fits y ω G
    swap
    · have : {ω | fits y ω G} = ∅ := by ext ω; simpa using fun h => hex ⟨ω, h⟩
      rw [this]; simp
    obtain ⟨ω0, h0⟩ := hex
    rw [lasts, replay_eq hf c hN h0]
    by_cases h1 : spent y f σ ω0 (fresh y σ G ω0 + 1) < c
    · rw [ite_eq_left h1]; dsimp only
      rw [← split_outcome hy G (σ (hist y σ ω0 (fresh y σ G ω0)))]
      exact tsum_le_tsum fun o => replay_lasts hy hf c n _ (by simp; omega)
    · rw [ite_eq_right h1]; dsimp only
      refine le_of_eq (setLIntegral_eq_zero (fits_meas hy _) fun ω hω => ?_)
      refine ite_eq_right fun h2 => h1 ?_
      rw [spent_agree hf hN h0 hω le_rfl]
      refine lt_of_le_of_lt (spent_mono ω ?_) h2
      rw [(fresh_agree (σ := σ) hN h0 hω).1]; exact (fresh_spec (y := y) (σ := σ) (ω := ω) hN).1

end Campaign


section Campaign
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]
variable {μ : Measure Ω} [IsFiniteMeasure μ] {y : I → ℕ → Ω → O} {f : I → List (I × O) → Ω → ℝ≥0∞} {σ : List (I × O) → I} {N : ℕ}

/-! #### What a play loses is measurable -/

lemma tape_meas (hy : ∀ i k, Measurable (y i k)) (σ : List (I × O) → I) : ∀ (t : ℕ) (H : List (I × O)), MeasurableSet {ω | hist y σ ω t = H}
  | 0, H => by simp only [hist]; exact MeasurableSet.const _
  | t + 1, [] => by simp [hist]
  | t + 1, (i, o) :: H => by
    have h1 : {ω | hist y σ ω (t + 1) = (i, o) :: H} = {ω | hist y σ ω t = H} ∩ ({ω | y (σ H) (tries (σ H) H) ω = o} ∩ {_ω | σ H = i}) := by
      ext ω; simp only [hist, Set.mem_ofPred_eq, List.cons.injEq, Prod.mk.injEq, Set.mem_inter_iff]
      constructor
      · rintro ⟨⟨h1, h2⟩, h3⟩; rw [h3] at h1 h2; exact ⟨h3, h2, h1⟩
      · rintro ⟨h3, h2, h1⟩; rw [h3]; exact ⟨⟨h1, h2⟩, rfl⟩
    rw [h1]
    exact (tape_meas hy σ t H).inter ((hy _ _ (measurableSet_singleton o)).inter (MeasurableSet.const _))

lemma paid_meas (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (σ : List (I × O) → I) (t : ℕ) : Measurable (paidOn y f σ · t) := by
  let _ : MeasurableSpace (List (I × O)) := ⊤
  have h1 : Measurable fun ω => hist y σ ω t := measurable_to_countable' fun H => tape_meas hy σ t H
  have h2 : Measurable fun q : List (I × O) × Ω => f (σ q.1) q.1 q.2 := measurable_from_prod_countable_right fun H => hfm (σ H) H
  exact h2.comp (h1.prodMk measurable_id)

lemma spent_meas (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (σ : List (I × O) → I) (t : ℕ) : Measurable (spent y f σ · t) :=
  Finset.measurable_sum _ fun s _ => paid_meas hy hfm σ s

/-! #### Sizes -/

lemma lasts_le (hy : ∀ i k, Measurable (y i k)) (π : Campaign I O) : ∀ n H, lasts μ y π n H ≤ μ {ω | fits y ω H}
  | 0, H => le_rfl
  | n + 1, H => by
    rw [lasts]; split
    · exact zero_le
    · refine (tsum_le_tsum fun o => lasts_le hy π n _).trans (le_of_eq ?_)
      have := split_outcome (μ := μ) hy H (by assumption) fun _ => 1
      simpa using this

lemma cost_le (hy : ∀ i k, Measurable (y i k)) {B : ℝ≥0∞} (hB : ∀ i H ω, f i H ω ≤ B) (π : Campaign I O) : ∀ n H, cost μ y f π n H ≤ n * (B * μ {ω | fits y ω H})
  | 0, H => by simp [cost]
  | n + 1, H => by
    rw [cost]; split
    · exact zero_le
    · rename_i i _
      have h1 := split_outcome (μ := μ) hy H i fun _ => 1
      simp only [setLIntegral_const, one_mul] at h1
      calc _ ≤ B * μ {ω | fits y ω H} + ∑' o, n * (B * μ {ω | fits y ω ((i, o) :: H)}) :=
            add_le_add ((lintegral_mono fun ω => hB i _ ω).trans (by simp)) (tsum_le_tsum fun o => cost_le hy hB π n _)
        _ = _ := by rw [ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, h1]; push_cast; ring

lemma risk_null (p : List (I × O) → I → ℝ≥0∞) : ∀ n H, μ {ω | fits y ω H} = 0 → riskOn μ y f p n H = 0
  | 0, _, _ => rfl
  | n + 1, H, h => by
    rw [riskOn]
    refine Finset.sum_eq_zero fun i _ => ?_
    have h1 : ∀ o, riskOn μ y f p n ((i, o) :: H) = 0 := fun o => risk_null p n _ (measure_mono_null (fun ω hω => hω.1) h)
    simp [h1, Measure.restrict_eq_zero.2 h]

/-! #### The greedy agent -/

/-- The bound on what is still to be lost after `H`, for a level `c`: `L` is the total loss of the competitor. -/
noncomputable def level (μ : Measure Ω) (y : I → ℕ → Ω → O) (L : Ω → ℝ≥0∞) (c : ℝ≥0∞) (H : List (I × O)) : ℝ≥0∞ :=
  2 * c * μ {ω | fits y ω H} + 4 * ∫⁻ ω in {ω | fits y ω H}, (L ω - c) ∂μ

variable {i0 : I} {P : List (I × O) → Campaign I O} {ρ : ℝ≥0∞} {Lib : Set (Campaign I O)}

lemma level_split (hy : ∀ i k, Measurable (y i k)) (L : Ω → ℝ≥0∞) (c : ℝ≥0∞) (H : List (I × O)) (i : I) : ∑' o, level μ y L c ((i, o) :: H) = level μ y L c H := by
  have h1 := split_outcome (μ := μ) hy H i fun _ => 1
  simp only [setLIntegral_const, one_mul] at h1
  simp only [level]
  rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, h1, split_outcome hy]

/-- Below a median of the competitor's loss the bound only falls as the level rises. -/
lemma level_down {L : Ω → ℝ≥0∞} (hL : Measurable L) {a c : ℝ≥0∞} (hc : c ≠ ⊤) (hca : c ≤ a) (H : List (I × O))
    (h : 2 * ∫⁻ ω in {ω | fits y ω H}, (if L ω < a then 1 else 0) ∂μ ≤ μ {ω | fits y ω H}) : level μ y L a H ≤ level μ y L c H := by
  set v := μ {ω | fits y ω H} with hv
  set m := ∫⁻ ω in {ω | fits y ω H}, (if L ω < a then 1 else 0) ∂μ with hm
  set w := ∫⁻ ω in {ω | fits y ω H}, (if L ω < a then 0 else 1) ∂μ with hw
  obtain ⟨d, rfl⟩ := exists_add_of_le hca
  have hs : MeasurableSet {ω | L ω < c + d} := hL measurableSet_Iio
  have h1 : m + w = v := by
    rw [hm, hw, ← lintegral_add_left (Measurable.ite hs measurable_const measurable_const), hv, ← setLIntegral_one]
    exact lintegral_congr fun ω => by split_ifs <;> simp
  have hvt : v ≠ ⊤ := measure_ne_top _ _
  have h2 : v ≤ 2 * w := by
    refine ENNReal.le_of_add_le_add_left hvt ?_
    calc v + v = 2 * m + 2 * w := by rw [← mul_add, h1, two_mul]
      _ ≤ _ := add_le_add h le_rfl
  have h3 : ∫⁻ ω in {ω | fits y ω H}, (L ω - (c + d)) ∂μ + d * w ≤ ∫⁻ ω in {ω | fits y ω H}, (L ω - c) ∂μ := by
    rw [hw, ← lintegral_const_mul _ (Measurable.ite hs measurable_const measurable_const), ← lintegral_add_left (f := fun ω => L ω - (c + d)) (hL.sub measurable_const)]
    refine lintegral_mono fun ω => ?_
    dsimp only
    split_ifs with h4
    · rw [mul_zero, add_zero]; exact tsub_le_tsub_left le_self_add _
    · rw [mul_one, ← tsub_tsub]
      exact (tsub_add_cancel_of_le (ENNReal.le_sub_of_add_le_left hc (not_lt.1 h4))).le
  calc level μ y L (c + d) H = 2 * c * v + (4 * ∫⁻ ω in {ω | fits y ω H}, (L ω - (c + d)) ∂μ + 2 * d * v) := by rw [level]; ring
    _ ≤ 2 * c * v + (4 * ∫⁻ ω in {ω | fits y ω H}, (L ω - (c + d)) ∂μ + 2 * d * (2 * w)) := by gcongr
    _ = 2 * c * v + 4 * (∫⁻ ω in {ω | fits y ω H}, (L ω - (c + d)) ∂μ + d * w) := by ring
    _ ≤ _ := by rw [level]; gcongr

lemma inForce_some (hP : ∀ H, P H H ≠ none) (H : List (I × O)) : inForce P H H ≠ none := by
  cases H with
  | nil => exact hP []
  | cons e H => rw [inForce]; split_ifs with h; · exact hP _
                · exact h

/-- At the start of a campaign, from the bound along it. -/
lemma at_start (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (hf : Foreseen y f) {l ρ0 : ℝ≥0∞} (hd : Drift y f l 0) (hρl : ρ0 * l ≤ ρ) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H ω, f i H ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ0 P) {n : ℕ} {G : List (I × O)} (hn : G.length + n = N) {R : ℝ≥0∞}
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
  have h2 : cost μ y f (replay y f σ a) n G ≤ l * a * v := (replay_cost hd hy hfm hf a n G hn).trans ((lintegral_mono fun ω => mul_le_mul_right tsub_le_self _).trans (by simp [v]))
  have h3 := replay_lasts (σ := σ) (μ := μ) hy hf a n G hn
  set m := ∫⁻ ω in {ω | fits y ω G}, (if spent y f σ ω N < a then 1 else 0) ∂μ
  have h4 := hbest _ (hLib a)
  have h5 : (ρ * φ * a) * (2 * m) ≤ (ρ * φ * a) * v := by
    calc _ = C * m := by rw [← haC]; ring
      _ ≤ C * lasts μ y (replay y f σ a) n G := by gcongr
      _ ≤ _ := h4
      _ ≤ ρ0 * (l * a * v * φ) := by gcongr
      _ = (ρ0 * l) * (a * v * φ) := by ring
      _ ≤ ρ * (a * v * φ) := by gcongr
      _ = _ := by ring
  exact (ENNReal.mul_le_mul_iff_right (mul_ne_zero (mul_ne_zero hρ0 hφ) ha0) (ENNReal.mul_ne_top (ENNReal.mul_ne_top hρt hφt) hat)).1 h5

/-- Along the play of the greedy agent. -/
lemma along (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (hf : Foreseen y f) {l ρ0 : ℝ≥0∞} (hd : Drift y f l 0) (hρl : ρ0 * l ≤ ρ) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H ω, f i H ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ0 P) : ∀ n G, G.length + n = N → ∀ c,
    riskOn μ y f (fun H i => if i = runs i0 P H then 1 else 0) n G + 2 * ρ * c * lasts μ y (inForce P G) n G ≤
      cost μ y f (inForce P G) n G + ρ * level μ y (spent y f σ · N) c G
  | 0, G, _, c => by
    rw [riskOn, cost, lasts, level, zero_add, zero_add, mul_add]
    refine le_trans (le_of_eq ?_) le_self_add; ring
  | n + 1, G, hn, c => by
    obtain ⟨i, hi⟩ := Option.ne_none_iff_exists'.1 (inForce_some hP.starts G)
    have hr : runs i0 P G = i := by rw [runs, hi]; rfl
    have hstep : ∀ o, riskOn μ y f (fun H i => if i = runs i0 P H then 1 else 0) n ((i, o) :: G) + 2 * ρ * c * lasts μ y (inForce P G) n ((i, o) :: G) ≤
        cost μ y f (inForce P G) n ((i, o) :: G) + ρ * level μ y (spent y f σ · N) c ((i, o) :: G) := by
      intro o
      have hl : ((i, o) :: G).length + n = N := by simp; omega
      have ih := along hy hfm hf hd hρl hBt hB hρ hρt hLib hP n ((i, o) :: G) hl
      by_cases h1 : inForce P G ((i, o) :: G) = none
      · rw [show inForce P ((i, o) :: G) = P ((i, o) :: G) by rw [inForce, ite_eq_left h1]] at ih
        have h2 := at_start hy hfm hf hd hρl hBt hB hρ hρt hLib hP hl (fun h => by subst h; rfl) (fun h => risk_null _ _ _ h) ih c
        cases n with
        | zero =>
          rw [riskOn, cost, lasts, level, zero_add, zero_add, mul_add]
          refine le_trans (le_of_eq ?_) le_self_add; ring
        | succ n =>
          rw [show lasts μ y (inForce P G) (n + 1) ((i, o) :: G) = 0 by rw [lasts, h1], mul_zero, add_zero]
          exact h2.trans le_add_self
      · rw [show inForce P ((i, o) :: G) = inForce P G by rw [inForce, ite_eq_right h1]] at ih
        exact ih c
    have h1 : riskOn μ y f (fun H i => if i = runs i0 P H then 1 else 0) (n + 1) G =
        ∫⁻ ω in {ω | fits y ω G}, f i G ω ∂μ + ∑' o, riskOn μ y f (fun H i => if i = runs i0 P H then 1 else 0) n ((i, o) :: G) := by
      rw [riskOn, Finset.sum_eq_single i (fun j _ hj => by rw [hr, ite_eq_right hj, zero_mul]) (by simp), hr, ite_eq_left rfl, one_mul]
    rw [h1, cost, lasts, hi]
    dsimp only
    rw [← ENNReal.tsum_mul_left, ← level_split hy _ c G i, ← ENNReal.tsum_mul_left, add_assoc, add_assoc,
      ← CompleteLattice.summable.tsum_add CompleteLattice.summable, ← CompleteLattice.summable.tsum_add CompleteLattice.summable]
    exact add_le_add le_rfl (tsum_le_tsum hstep)

/-- Any prior, skills tied in any way, any number of them, practice may harm: only what the next practice loses must be known beforehand. The agent that always runs a campaign whose
expected loss per chance of carrying the life to its end is within `ρ` of the least in the library loses at most `4 ρ` times what `σ` loses over the `N` episodes, for every `σ` whose
replays up to a budget are in the library. -/
theorem campaign_ratio (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (hf : Foreseen y f) {l ρ0 : ℝ≥0∞} (hd : Drift y f l 0) (hρl : ρ0 * l ≤ ρ) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H ω, f i H ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ0 P) (i0 : I) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn y f (runs i0 P) ω t ∂μ ≤ 4 * ρ * ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn y f σ ω t ∂μ := by
  rw [← riskOn_eq hy hfm]
  have h := at_start hy hfm hf hd hρl hBt hB hρ hρt hLib hP (n := N) (G := []) (by simp) (fun h => by subst h; rfl) (fun h => risk_null _ _ _ h)
    (along (i0 := i0) hy hfm hf hd hρl hBt hB hρ hρt hLib hP N [] (by simp)) 0
  refine h.trans (le_of_eq ?_)
  simp [level, fits, spent]; ring

/-! #### The rule exists -/

lemma cost_congr {π π' : Campaign I O} (h : ∀ G, G.length < N → π G = π' G) : ∀ n G, G.length + n = N → cost μ y f π n G = cost μ y f π' n G ∧ lasts μ y π n G = lasts μ y π' n G
  | 0, _, _ => ⟨rfl, rfl⟩
  | n + 1, G, hn => by
    have h1 := h G (by omega)
    rw [cost, cost, lasts, lasts, h1]
    cases π' G with
    | none => exact ⟨rfl, rfl⟩
    | some i =>
      have h2 := fun o => cost_congr h n ((i, o) :: G) (by simp; omega)
      exact ⟨by dsimp only; rw [tsum_congr fun o => (h2 o).1], by dsimp only; rw [tsum_congr fun o => (h2 o).2]⟩

lemma lasts_const (hy : ∀ i k, Measurable (y i k)) (i : I) : ∀ n H, lasts μ y (fun _ => some i) n H = μ {ω | fits y ω H}
  | 0, _ => rfl
  | n + 1, H => by
    rw [lasts]; dsimp only
    rw [tsum_congr fun o => lasts_const hy i n _]
    have := split_outcome (μ := μ) hy H i fun _ => 1
    simpa using this

lemma short_finite (α : Type*) [Finite α] : ∀ n : ℕ, {l : List α | l.length < n}.Finite
  | 0 => by simp
  | n + 1 => by
    refine ((Set.finite_singleton ([] : List α)).union (Set.Finite.image2 List.cons (Set.finite_univ (α := α)) (short_finite α n))).subset fun l hl => ?_
    cases l with
    | nil => exact Or.inl rfl
    | cons a l => exact Or.inr ⟨a, trivial, l, by simpa using hl, rfl⟩

/-- A finite library that contains one campaign which never stops has a campaign of least price after every history. -/
theorem greedy_finite {Lib : Set (Campaign I O)} (hL : Lib.Finite) {i1 : I} (h1 : (fun _ => some i1) ∈ Lib) (hy : ∀ i k, Measurable (y i k)) :
    ∃ P, Greedy μ y f N Lib 1 P ∧ ∀ H, P H ∈ Lib := by
  have key : ∀ H : List (I × O), ∃ π ∈ Lib, π H ≠ none ∧ (H.length < N → μ {ω | fits y ω H} ≠ 0 → lasts μ y π (N - H.length) H ≠ 0) ∧
      (H.length < N → ∀ π' ∈ Lib, cost μ y f π (N - H.length) H * lasts μ y π' (N - H.length) H ≤ cost μ y f π' (N - H.length) H * lasts μ y π (N - H.length) H) := by
    intro H
    by_cases hv : μ {ω | fits y ω H} = 0
    · refine ⟨_, h1, by simp, fun _ h => absurd hv h, fun _ π' _ => ?_⟩
      rw [le_antisymm ((lasts_le hy π' _ H).trans hv.le) zero_le, mul_zero]; exact zero_le
    by_cases hN : H.length < N
    swap
    · exact ⟨_, h1, by simp, fun h => absurd h hN, fun h => absurd h hN⟩
    have ht : ∀ π, lasts μ y π (N - H.length) H ≠ ⊤ := fun π => ((lasts_le hy π _ H).trans_lt (measure_lt_top _ _)).ne
    obtain ⟨π, ⟨hπ, h2⟩, hmin⟩ := Set.exists_min_image {π ∈ Lib | lasts μ y π (N - H.length) H ≠ 0} (fun π => cost μ y f π (N - H.length) H / lasts μ y π (N - H.length) H)
      (hL.subset fun _ h => h.1) ⟨_, h1, by rw [lasts_const hy]; exact hv⟩
    refine ⟨π, hπ, fun h => h2 ?_, fun _ _ => h2, fun _ π' hπ' => ?_⟩
    · obtain ⟨m, hm⟩ : ∃ m, N - H.length = m + 1 := ⟨N - H.length - 1, by omega⟩
      rw [hm, lasts, h]
    · by_cases h0 : lasts μ y π' (N - H.length) H = 0
      · rw [h0, mul_zero]; exact zero_le
      have h3 := hmin π' ⟨hπ', h0⟩
      rwa [ENNReal.div_le_iff h2 (ht _), ← ENNReal.mul_div_right_comm, ENNReal.le_div_iff_mul_le (Or.inl h0) (Or.inl (ht _))] at h3
  choose P h0 h1 h2 h3 using key
  exact ⟨P, ⟨h1, h2, fun H hH π hπ => by rw [one_mul]; exact h3 H hH π hπ⟩, h0⟩

/-- With finitely many outcomes the least price over all campaigns is attained, so the library may be everything and `ρ = 1`. -/
theorem greedy_exists [Finite O] [Nonempty I] (hy : ∀ i k, Measurable (y i k)) : ∃ P, Greedy μ y f N Set.univ 1 P := by
  obtain ⟨i1⟩ := ‹Nonempty I›
  have : Finite {G : List (I × O) // G.length < N} := (short_finite (I × O) N).to_subtype
  let ext : ({G : List (I × O) // G.length < N} → Option I) → Campaign I O := fun q G => if h : G.length < N then q ⟨G, h⟩ else none
  obtain ⟨P, hP, -⟩ := greedy_finite (μ := μ) (f := f) (N := N) (Lib := insert (fun _ => some i1) (Set.range ext)) ((Set.finite_range ext).insert _) (Set.mem_insert _ _) hy
  refine ⟨P, hP.starts, hP.ends, fun H hH π _ => ?_⟩
  obtain ⟨h1, h2⟩ := cost_congr (μ := μ) (y := y) (f := f) (N := N) (π := π) (π' := ext fun G => π G) (fun G hG => by simp [ext, hG]) (N - H.length) H (by omega)
  rw [h1, h2]
  exact hP.best H hH _ (Set.mem_insert_of_mem _ ⟨fun G => π G, rfl⟩)

/-- So there is an agent that loses at most four times what any agent loses, the Bayes optimum included, and it looks only for the least price at each start. -/
theorem campaign_four [Finite O] [Nonempty I] (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i H, Measurable (f i H)) (hf : Foreseen y f) {l : ℝ≥0∞} (hl : 1 ≤ l) (hlt : l ≠ ⊤) (hd : Drift y f l 0) {B : ℝ≥0∞} (hBt : B ≠ ⊤)
    (hB : ∀ i H ω, f i H ω ≤ B) (i0 : I) : ∃ P, Greedy μ y f N Set.univ 1 P ∧ ∀ σ : List (I × O) → I,
      ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn y f (runs i0 P) ω t ∂μ ≤ 4 * l * ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn y f σ ω t ∂μ := by
  obtain ⟨P, hP⟩ := greedy_exists (μ := μ) (y := y) (f := f) (N := N) hy
  exact ⟨P, hP, fun σ => by simpa using campaign_ratio (σ := σ) (ρ := l) hy hfm hf hd (by rw [one_mul]) hBt hB hl hlt (fun _ => Set.mem_univ _) hP i0⟩

end Campaign



/-! ### Practice that wrecks the others: the price does not see it -/
namespace Wreck

/-- Two skills, two worlds. `true` is a gamble: its first practice shows whether it worked. -/
def shown (i : Bool) (_ : ℕ) (ω : Bool) : Bool := if i then ω else true

/-- The gamble costs 1 and the sure way 3, once. After either worked everything is free. After a failed gamble every practice of every skill loses `V`. -/
noncomputable def toll (V : ℝ≥0∞) (i : Bool) (H : List (Bool × Bool)) (_ : Bool) : ℝ≥0∞ :=
  if (true, false) ∈ H then V else if H = [] then (if i then 1 else 3) else 0

noncomputable def coin : Measure Bool := Measure.dirac true + Measure.dirac false
instance : IsFiniteMeasure coin := by unfold coin; infer_instance

/-- Gamble; stop if it failed. -/
noncomputable def once : Campaign Bool Bool := fun H => if (true, false) ∈ H then none else some true

lemma hy (i : Bool) (k : ℕ) : Measurable (shown i k) := measurable_of_countable _
lemma known (V : ℝ≥0∞) : Foreseen shown (toll V) := fun _ _ _ _ _ _ => rfl

lemma worked (V : ℝ≥0∞) : ∀ n H, H ≠ [] → (true, false) ∉ H → {ω | fits shown ω H} = {true} → cost coin shown (toll V) once n H = 0 ∧ lasts coin shown once n H = 1
  | 0, H, _, _, h => ⟨rfl, by rw [lasts, h]; simp [coin]⟩
  | n + 1, H, h1, h2, h3 => by
    have h4 : {ω | fits shown ω ((true, true) :: H)} = {true} := by
      ext ω; simp only [fits, shown, Set.mem_ofPred_eq, ite_true]; rw [show fits shown ω H ↔ ω ∈ ({true} : Set Bool) by rw [← h3]; rfl]; simp
    have h5 : {ω | fits shown ω ((true, false) :: H)} = ∅ := by
      ext ω; simp only [fits, shown, Set.mem_ofPred_eq, ite_true]; rw [show fits shown ω H ↔ ω ∈ ({true} : Set Bool) by rw [← h3]; rfl]; simp
    obtain ⟨h6, h7⟩ := worked V n ((true, true) :: H) (by simp) (by simpa using h2) h4
    have h8 : cost coin shown (toll V) once n ((true, false) :: H) = 0 := by cases n <;> simp [cost, once]
    have h9 : lasts coin shown once n ((true, false) :: H) = 0 := le_antisymm ((lasts_le hy _ n _).trans (by rw [h5]; simp)) zero_le
    constructor
    · rw [cost, once, ite_eq_right h2]; dsimp only
      rw [tsum_bool, h6, h8]; simp [toll, h1, h2]
    · rw [lasts, once, ite_eq_right h2]; dsimp only
      rw [tsum_bool, h7, h9]; simp

lemma once_start (V : ℝ≥0∞) (n : ℕ) : cost coin shown (toll V) once (n + 2) [] = 2 ∧ lasts coin shown once (n + 2) [] = 1 := by
  have h4 : {ω | fits shown ω [(true, true)]} = {true} := by ext ω; simp [fits, shown]
  obtain ⟨h6, h7⟩ := worked V (n + 1) [(true, true)] (by simp) (by simp) h4
  have h8 : cost coin shown (toll V) once (n + 1) [(true, false)] = 0 := by simp [cost, once]
  have h9 : lasts coin shown once (n + 1) [(true, false)] = 0 := by simp [lasts, once]
  constructor
  · rw [cost, once, ite_eq_right (by simp)]; dsimp only
    rw [tsum_bool, h6, h8]; simp [toll, fits, coin]; norm_num
  · rw [lasts, once, ite_eq_right (by simp)]; dsimp only
    rw [tsum_bool, h7, h9]; simp

/-- **No constant when practice of one skill can spoil the others.** Everything a next practice loses is known, and the library holds all campaigns. The sure way loses 3 in either case.
The rule of least price gambles, whatever `V` and `N` are, and loses at least `(N - 1) V` in one of the two cases. -/
theorem wreck (V : ℝ≥0∞) {N : ℕ} (hN : 2 ≤ N) (i0 : Bool) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn shown (toll V) (fun _ => false) ω t ∂coin = 6 ∧
    (∃ P, Greedy coin shown (toll V) N Set.univ 1 P) ∧
    ∀ P, Greedy coin shown (toll V) N Set.univ 1 P → (N - 1 : ℕ) * V ≤ ∫⁻ ω, ∑ t ∈ Finset.range N, paidOn shown (toll V) (runs i0 P) ω t ∂coin := by
  refine ⟨?_, greedy_exists hy, fun P hP => ?_⟩
  · have h1 : ∀ ω t, paidOn shown (toll V) (fun _ => false) ω t = if t = 0 then 3 else 0 := by
      intro ω t
      have h2 : ∀ t, (true, false) ∉ hist shown (fun _ => false) ω t := by
        intro t; induction t with
        | zero => simp [hist]
        | succ t ih => simpa [hist] using ih
      rw [paidOn, toll, ite_eq_right (h2 t)]
      cases t with
      | zero => simp [hist]
      | succ t => simp [hist]
    simp_rw [h1]
    rw [show (∑ t ∈ Finset.range N, if t = 0 then (3 : ℝ≥0∞) else 0) = 3 by
      rw [Finset.sum_ite_eq', ite_eq_left (Finset.mem_range.2 (by omega))]]
    simp [coin]; norm_num
  · obtain ⟨n, rfl⟩ : ∃ n, N = n + 2 := ⟨N - 2, by omega⟩
    have hstart : P [] [] = some true := by
      obtain ⟨i, hi⟩ := Option.ne_none_iff_exists'.1 (hP.starts [])
      cases i with
      | true => exact hi
      | false =>
        exfalso
        have h1 := hP.best [] (by simp) once (Set.mem_univ _)
        obtain ⟨h2, h3⟩ := once_start V n
        simp only [List.length_nil, Nat.sub_zero, h2, h3, mul_one, one_mul] at h1
        have h4 : (6 : ℝ≥0∞) ≤ cost coin shown (toll V) (P []) (n + 2) [] := by
          rw [cost, hi]; dsimp only
          refine le_trans (le_of_eq ?_) le_self_add
          simp [toll, fits, coin]; norm_num
        have h5 : lasts coin shown (P []) (n + 2) [] ≤ 2 := (lasts_le hy _ _ _).trans (le_of_eq (by simp [fits, coin]; norm_num))
        have h6 := h4.trans (h1.trans (mul_le_mul_right h5 2))
        norm_num at h6
    have hr : runs i0 P [] = true := by rw [runs, inForce, hstart]; rfl
    have hm : ∀ t, (true, false) ∈ hist shown (runs i0 P) false (t + 1) := by
      intro t; induction t with
      | zero => simp [hist, hr, shown]
      | succ t ih => rw [hist]; exact List.mem_cons_of_mem _ ih
    have h1 : ((n + 2 - 1 : ℕ) : ℝ≥0∞) * V ≤ ∑ t ∈ Finset.range (n + 2), paidOn shown (toll V) (runs i0 P) false t := by
      rw [Finset.sum_range_succ']
      refine le_trans (le_of_eq ?_) le_self_add
      rw [Finset.sum_congr rfl fun t _ => show paidOn shown (toll V) (runs i0 P) false (t + 1) = V by rw [paidOn, toll, ite_eq_left (hm t)]]
      simp
    refine h1.trans ?_
    rw [coin, lintegral_add_measure, lintegral_dirac, lintegral_dirac]
    exact le_add_self
end Wreck

end Linked
end Practice
end Bamdp

#print axioms Bamdp.Practice.Linked.campaign_ratio
#print axioms Bamdp.Practice.Linked.campaign_four
#print axioms Bamdp.Practice.Linked.Wreck.wreck
