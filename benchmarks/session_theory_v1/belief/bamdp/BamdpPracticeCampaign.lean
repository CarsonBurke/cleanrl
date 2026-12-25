import BamdpPractice

/-!
# Campaigns: several episodes, across skills, priced by loss per chance of lasting

Skills may be tied under the prior, so that practising one tells about another, and a price per skill has no factor. The unit of choice is a campaign (`Campaign`): a plan that says after
every history which skill to practise, or to stop. Its price is its expected loss divided by the chance that it is still going at the end of the life, episode `N`. The agent (`runs`) starts a
campaign of least price, follows it until it stops, and prices again. The price has no constants and no phases.

* `campaign_ratio`: any prior, any number of skills, practice may help or harm its own skill at will. If the loss of the next practice of each skill is a function of that skill's own past outcomes (`Foreseen`; `foreseen_iff` in `BamdpCampaignLoss`),
  the agent that picks campaigns within a factor `ρ` of the least price in a library loses at most `4 ρ` times what `σ` loses over the `N` episodes, for every agent `σ` whose replays up to a
  budget (`replay`) are in the library.
* `campaign_four`: with finitely many outcomes the library may be all campaigns and `ρ = 1`: a factor 4 against every agent, the Bayes optimum included.
* `campaign_rough`: forecasts `f` with (true loss) ≤ `f` ≤ `l` (true loss) + `e`: `4 ρ (l loss + N e)`.
* `campaign_noise`: only the mean loss of the next practice need be known, if what other skills have shown does not move that mean.
* `campaign_independent`: so for independent skills the factor is 4 however much practice harms.
* `foreseen_needed`: without `Foreseen` there is no constant for finite libraries. In a family with `J + 1` skills the rule loses at least `J / 4` times what one campaign of its library loses.
  That campaign loses much, but seldom, and in the cases that the other skills leave over. The factor is the logarithm of 1 / (chance of the large loss).

Proof. `level c H = 2 c μ(H) + 4 ∫_H (L - c)⁺`, `L` the total loss of `σ`, bounds what the rule has still to lose, for every `c` (`along`). A campaign that lasts with chance `φ` lowers it by
`2 c φ`. The replay with budget `c` costs at most `c μ(H)` and lasts at least as often as `L < c`, so the least price is at most `2 c` when `c` is above the median of `L`
(`at_start`, `level_down`).

What it does not say.
* Loss counts from 0, not from the best practice of the world. If the best practice still loses, the factor applies to that loss too.
* The best plan for a whole life is itself a campaign, so with all campaigns in the library another choice from the same library has factor 1. The library of
  `campaign_ratio` holds such a plan too, as the replay without a budget (`whole_life`), so the factor 4 gains nothing there. `campaign_median` in `BamdpCampaignMedian` needs only campaigns that stop in up to about half of the cases.
* `foreseen_needed` is for that library. With all campaigns the ratio is `1 + J / 4` in exact computation for `J ≤ 6` and `N = 16 * 2 ^ J`, not proved. In short lives (`N = 2 J + 20`) it stays below
  1.51 up to `J = 8`.
* The factor 4 is an upper bound. No claim that anything here is new; greedy choice with factor 4 is known for min-sum set cover (Feige, Lovász, Tetali)
  and for its adaptive form (Golovin and Krause, arXiv 1003.3967). The part here is the replay, which gives a price bound for practice on a tape.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice

/-! ### Campaigns -/

section Campaign
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]

/-- A campaign: which skill to practise after which history, or to stop. It may go through several skills and depends on all that was seen. -/
abbrev Campaign (I O : Type*) := List (I × O) → Option I

/-- Expected loss of campaign `π` from history `H` until it stops or `n` episodes are over, on the worlds that fit `H`. -/
noncomputable def cost (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (π : Campaign I O) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => match π H with
    | none => 0
    | some i => ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ + ∑' o, cost μ y f π n ((i, o) :: H)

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
structure Greedy (μ : Measure Ω) (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (N : ℕ) (Lib : Set (Campaign I O)) (ρ : ℝ≥0∞) (P : List (I × O) → Campaign I O) : Prop where
  starts : ∀ H, P H H ≠ none
  ends : ∀ H, H.length < N → μ {ω | fits y ω H} ≠ 0 → lasts μ y (P H) (N - H.length) H ≠ 0
  best : ∀ H, H.length < N → ∀ π ∈ Lib, cost μ y f (P H) (N - H.length) H * lasts μ y π (N - H.length) H ≤ ρ * (cost μ y f π (N - H.length) H * lasts μ y (P H) (N - H.length) H)

/-- What the next practice of a skill loses is known beforehand. -/
def Foreseen (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) : Prop :=
  ∀ H i ω ω', fits y ω H → fits y ω' H → f i (tries i H) ω = f i (tries i H) ω'

variable {μ : Measure Ω} {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞}

/-! #### Replaying another agent up to a budget -/

/-- The episode of `σ`'s play in world `ω` at which it first needs a practice that `G` does not contain. -/
noncomputable def fresh (y : I → ℕ → Ω → O) (σ : List (I × O) → I) (G : List (I × O)) (ω : Ω) : ℕ :=
  sInf {t | tries (σ (hist y σ ω t)) G ≤ tries (σ (hist y σ ω t)) (hist y σ ω t)}

/-- Loss of `σ` before episode `t`. -/
noncomputable def spent (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (σ : List (I × O) → I) (ω : Ω) (t : ℕ) : ℝ≥0∞ := ∑ s ∈ Finset.range t, paid y f σ ω s

/-- Play `σ` through on what is already known, practise what it needs next, and stop when the loss of `σ` would reach the budget `c`. -/
noncomputable def replay (y : I → ℕ → Ω → O) (f : I → ℕ → Ω → ℝ≥0∞) (σ : List (I × O) → I) (c : ℝ≥0∞) : Campaign I O := fun G =>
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

lemma foreseen_past (hf : Foreseen y f) {i : I} {k : ℕ} : ∀ {G : List (I × O)}, fits y ω G → fits y ω' G → k < tries i G → f i k ω = f i k ω'
  | [], _, _, h => absurd h (Nat.not_lt_zero _)
  | e :: G, h1, h2, h => by
    by_cases h3 : k < tries i G
    · exact foreseen_past hf h1.1 h2.1 h3
    · simp only [tries] at h
      by_cases h4 : e.1 = i
      · rw [ite_eq_left h4] at h; obtain rfl : k = tries i G := by omega
        exact hf G i ω ω' h1.1 h2.1
      · rw [ite_eq_right h4] at h; omega

lemma spent_agree (hf : Foreseen y f) (hN : G.length < N) (h : fits y ω G) (h' : fits y ω' G) {t : ℕ} (ht : t ≤ fresh y σ G ω + 1) :
    spent y f σ ω t = spent y f σ ω' t := by
  obtain ⟨-, h2⟩ := fresh_agree (σ := σ) hN h h'
  refine Finset.sum_congr rfl fun s hs => ?_
  have hs' := Finset.mem_range.1 hs
  rw [paid, paid, ← h2 s (by omega)]
  rcases Nat.lt_or_ge s (fresh y σ G ω) with h3 | h3
  · exact foreseen_past hf h h' ((fresh_spec (y := y) (σ := σ) (ω := ω) hN).2.2 s h3)
  · obtain rfl : s = fresh y σ G ω := by omega
    rw [fresh_eq hN]; exact hf G _ ω ω' h h'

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

lemma paid_eq_next (hN : G.length < N) : paid y f σ ω (fresh y σ G ω) = f (σ (hist y σ ω (fresh y σ G ω))) (tries (σ (hist y σ ω (fresh y σ G ω))) G) ω := by
  rw [paid, fresh_eq hN]

variable [IsFiniteMeasure μ]

/-- The replay stays within its budget. -/
lemma replay_cost (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) (c : ℝ≥0∞) : ∀ n G, G.length + n = N →
    cost μ y f (replay y f σ c) n G ≤ ∫⁻ ω in {ω | fits y ω G}, (c - spent y f σ ω (fresh y σ G ω)) ∂μ
  | 0, G, _ => by simp [cost]
  | n + 1, G, hn => by
    have hN : G.length < N := by omega
    by_cases hex : ∃ ω, fits y ω G
    swap
    · have : {ω | fits y ω G} = ∅ := by ext ω; simpa using fun h => hex ⟨ω, h⟩
      rw [cost, replay, dite_eq_right hex]; exact zero_le
    obtain ⟨ω0, h0⟩ := hex
    rw [cost, replay_eq hf c hN h0]
    by_cases h1 : spent y f σ ω0 (fresh y σ G ω0 + 1) < c
    swap
    · rw [ite_eq_right h1]; exact zero_le
    rw [ite_eq_left h1]
    dsimp only
    set b := σ (hist y σ ω0 (fresh y σ G ω0)) with hb
    calc _ ≤ ∫⁻ ω in {ω | fits y ω G}, f b (tries b G) ω ∂μ + ∑' o, ∫⁻ ω in {ω | fits y ω ((b, o) :: G)}, (c - spent y f σ ω (fresh y σ G ω + 1)) ∂μ := by
          refine add_le_add le_rfl (tsum_le_tsum fun o => ?_)
          rcases Nat.eq_zero_or_pos n with h2 | h2
          · subst h2; simp [cost]
          refine (replay_cost hy hfm hf c n ((b, o) :: G) (by simp; omega)).trans (setLIntegral_mono' (fits_meas hy _) fun ω hω => tsub_le_tsub_left (spent_mono ω ?_) _)
          have h3 : b = σ (hist y σ ω (fresh y σ G ω)) := by
            obtain ⟨h4, h5⟩ := fresh_agree (σ := σ) hN h0 hω.1
            rw [hb, ← h4, h5 _ le_rfl]
          have hlen : ((b, o) :: G).length < N := by simp; omega
          rw [h3] at hlen ⊢; exact fresh_next hN hlen
      _ = ∫⁻ ω in {ω | fits y ω G}, (f b (tries b G) ω + (c - spent y f σ ω (fresh y σ G ω + 1))) ∂μ := by
          rw [split_outcome hy, ← lintegral_add_left (hfm _ _)]
      _ ≤ _ := setLIntegral_mono' (fits_meas hy _) fun ω hω => by
          obtain ⟨h4, h5⟩ := fresh_agree (σ := σ) hN h0 hω
          have h6 : f b (tries b G) ω = paid y f σ ω (fresh y σ G ω) := by rw [paid_eq_next hN, hb, ← h4, h5 _ le_rfl]
          have h7 : spent y f σ ω (fresh y σ G ω + 1) < c := by
            rw [← h4, ← spent_agree (σ := σ) hf hN h0 hω le_rfl]; exact h1
          have h8 : spent y f σ ω (fresh y σ G ω + 1) = spent y f σ ω (fresh y σ G ω) + paid y f σ ω (fresh y σ G ω) := Finset.sum_range_succ _ _
          have h9 : spent y f σ ω (fresh y σ G ω) ≠ ⊤ := fun h => by rw [h8, h, top_add] at h7; exact not_top_lt h7
          rw [h6]
          refine ENNReal.le_sub_of_add_le_left h9 ?_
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
variable {μ : Measure Ω} [IsFiniteMeasure μ] {y : I → ℕ → Ω → O} {f : I → ℕ → Ω → ℝ≥0∞} {σ : List (I × O) → I} {N : ℕ}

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

lemma paid_meas (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (σ : List (I × O) → I) (t : ℕ) : Measurable (paid y f σ · t) := by
  let _ : MeasurableSpace (List (I × O)) := ⊤
  have h1 : Measurable fun ω => hist y σ ω t := measurable_to_countable' fun H => tape_meas hy σ t H
  have h2 : Measurable fun q : List (I × O) × Ω => f (σ q.1) (tries (σ q.1) q.1) q.2 := measurable_from_prod_countable_right fun H => hfm (σ H) (tries (σ H) H)
  exact h2.comp (h1.prodMk measurable_id)

lemma spent_meas (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (σ : List (I × O) → I) (t : ℕ) : Measurable (spent y f σ · t) :=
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

lemma cost_le (hy : ∀ i k, Measurable (y i k)) {B : ℝ≥0∞} (hB : ∀ i k ω, f i k ω ≤ B) (π : Campaign I O) : ∀ n H, cost μ y f π n H ≤ n * (B * μ {ω | fits y ω H})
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

lemma risk_null (p : List (I × O) → I → ℝ≥0∞) : ∀ n H, μ {ω | fits y ω H} = 0 → risk μ y f p n H = 0
  | 0, _, _ => rfl
  | n + 1, H, h => by
    rw [risk]
    refine Finset.sum_eq_zero fun i _ => ?_
    have h1 : ∀ o, risk μ y f p n ((i, o) :: H) = 0 := fun o => risk_null p n _ (measure_mono_null (fun ω hω => hω.1) h)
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
lemma at_start (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ P) {n : ℕ} {G : List (I × O)} (hn : G.length + n = N) {R : ℝ≥0∞}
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
  have h2 : cost μ y f (replay y f σ a) n G ≤ a * v := (replay_cost hy hfm hf a n G hn).trans ((lintegral_mono fun ω => tsub_le_self).trans (by simp [v]))
  have h3 := replay_lasts (σ := σ) (μ := μ) hy hf a n G hn
  set m := ∫⁻ ω in {ω | fits y ω G}, (if spent y f σ ω N < a then 1 else 0) ∂μ
  have h4 := hbest _ (hLib a)
  have h5 : (ρ * φ * a) * (2 * m) ≤ (ρ * φ * a) * v := by
    calc _ = C * m := by rw [← haC]; ring
      _ ≤ C * lasts μ y (replay y f σ a) n G := by gcongr
      _ ≤ _ := h4
      _ ≤ ρ * (a * v * φ) := by gcongr
      _ = _ := by ring
  exact (ENNReal.mul_le_mul_iff_right (mul_ne_zero (mul_ne_zero hρ0 hφ) ha0) (ENNReal.mul_ne_top (ENNReal.mul_ne_top hρt hφt) hat)).1 h5

/-- Along the play of the greedy agent. -/
lemma along (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ P) : ∀ n G, G.length + n = N → ∀ c,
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
      have ih := along hy hfm hf hBt hB hρ hρt hLib hP n ((i, o) :: G) hl
      by_cases h1 : inForce P G ((i, o) :: G) = none
      · rw [show inForce P ((i, o) :: G) = P ((i, o) :: G) by rw [inForce, ite_eq_left h1]] at ih
        have h2 := at_start hy hfm hf hBt hB hρ hρt hLib hP hl (fun h => by subst h; rfl) (fun h => risk_null _ _ _ h) ih c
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

/-- Any prior, skills tied in any way, any number of them, practice may harm: only what the next practice loses must be known beforehand. The agent that always runs a campaign whose
expected loss per chance of carrying the life to its end is within `ρ` of the least in the library loses at most `4 ρ` times what `σ` loses over the `N` episodes, for every `σ` whose
replays up to a budget are in the library. -/
theorem campaign_ratio (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ P) (i0 : I) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f (runs i0 P) ω t ∂μ ≤ 4 * ρ * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f σ ω t ∂μ := by
  rw [← risk_eq hy hfm]
  have h := at_start hy hfm hf hBt hB hρ hρt hLib hP (n := N) (G := []) (by simp) (fun h => by subst h; rfl) (fun h => risk_null _ _ _ h)
    (along (i0 := i0) hy hfm hf hBt hB hρ hρt hLib hP N [] (by simp)) 0
  refine h.trans (le_of_eq ?_)
  simp [level, fits, spent]; ring

/-- When losses are only roughly known: the rule reckons with forecasts `f` that are never below the true losses `g` and at most `l` times them plus `e`. -/
theorem campaign_rough [IsProbabilityMeasure μ] (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hLib : ∀ c, replay y f σ c ∈ Lib) (hP : Greedy μ y f N Lib ρ P) (i0 : I) {g : I → ℕ → Ω → ℝ≥0∞} {l e : ℝ≥0∞} (hl : l ≠ ⊤)
    (h1 : ∀ i k ω, g i k ω ≤ f i k ω) (h2 : ∀ i k ω, f i k ω ≤ l * g i k ω + e) :
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g (runs i0 P) ω t ∂μ ≤ 4 * ρ * (l * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g σ ω t ∂μ + N * e) := by
  refine (lintegral_mono fun ω => Finset.sum_le_sum fun t _ => h1 _ _ ω).trans ((campaign_ratio hy hfm hf hBt hB hρ hρt hLib hP i0).trans (mul_le_mul_right ?_ _))
  calc _ ≤ ∫⁻ ω, (l * ∑ t ∈ Finset.range N, paid y g σ ω t + N * e) ∂μ := lintegral_mono fun ω => by
        dsimp only
        rw [Finset.mul_sum, show (N : ℝ≥0∞) * e = ∑ _t ∈ Finset.range N, e by simp, ← Finset.sum_add_distrib]
        exact Finset.sum_le_sum fun t _ => h2 _ _ ω
    _ = _ := by rw [lintegral_add_right _ measurable_const, lintegral_const_mul' _ _ hl]; simp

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
theorem campaign_four [Finite O] [Nonempty I] (hy : ∀ i k, Measurable (y i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f) {B : ℝ≥0∞} (hBt : B ≠ ⊤)
    (hB : ∀ i k ω, f i k ω ≤ B) (i0 : I) : ∃ P, Greedy μ y f N Set.univ 1 P ∧ ∀ σ : List (I × O) → I,
      ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f (runs i0 P) ω t ∂μ ≤ 4 * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y f σ ω t ∂μ := by
  obtain ⟨P, hP⟩ := greedy_exists (μ := μ) (y := y) (f := f) (N := N) hy
  exact ⟨P, hP, fun σ => by simpa using campaign_ratio (σ := σ) hy hfm hf hBt hB le_rfl ENNReal.one_ne_top (fun _ => Set.mem_univ _) hP i0⟩

end Campaign


/-! #### The one hypothesis is needed -/

namespace Surprise

/-- Of `2 ^ J` equally likely cases, how many are world `k`. -/
def many (J k : ℕ) : ℕ := if k < J then 2 ^ (J - 1 - k) else 1

/-- Worlds `0, ..., J`. -/
noncomputable def cases (J : ℕ) : Measure ℕ := ∑ k ∈ Finset.range (J + 1), (many J k : ℝ≥0∞) • Measure.dirac k

/-- Skill `i < J` turns out free in world `i`; skill `J` turns out free always. -/
def free (J : ℕ) (i : Fin (J + 1)) (_ : ℕ) (ω : ℕ) : Bool := decide (i.val = J ∨ ω = i.val)

/-- A practice of skill `i < J` loses `2 ^ i`, or nothing once it has come up free. The first practice of skill `J` loses `4 * 2 ^ J` in world `J` and nothing in the others. -/
noncomputable def toll (J : ℕ) (i : Fin (J + 1)) (k ω : ℕ) : ℝ≥0∞ :=
  if i.val = J then (if k = 0 ∧ ω = J then 4 * 2 ^ J else 0) else if k ≠ 0 ∧ ω = i.val then 0 else 2 ^ i.val

/-- Practise skill `i`; stop if it did not come up free. -/
def once (J : ℕ) (i : Fin (J + 1)) (H : List (Fin (J + 1) × Bool)) : Option (Fin (J + 1)) := if H.head? = some (i, false) then none else some i

/-- Skills `0, ..., t - 1` have failed. -/
def path (J : ℕ) : ℕ → List (Fin (J + 1) × Bool)
  | 0 => []
  | t + 1 => (Fin.ofNat (J + 1) t, false) :: path J t

variable {J : ℕ}

lemma many_tail : ∀ J t, t ≤ J → ∑ k ∈ Finset.range (J + 1), (if t ≤ k then many J k else 0) = 2 ^ (J - t)
  | J, t, h => by
    have key : ∀ J t, t ≤ J → ∑ k ∈ Finset.range J, (if t ≤ k then 2 ^ (J - 1 - k) else 0) + 1 = 2 ^ (J - t) := by
      intro J
      induction J with
      | zero => intro t h; simp
      | succ J ih =>
        intro t h
        rcases Nat.lt_or_ge J t with h1 | h1
        · rw [Finset.sum_eq_zero fun k hk => ite_eq_right (by have := Finset.mem_range.1 hk; omega), show J + 1 - t = 0 by omega]; rfl
        · have h2 : ∀ k ∈ Finset.range J, (if t ≤ k then 2 ^ (J + 1 - 1 - k) else 0) = 2 * (if t ≤ k then 2 ^ (J - 1 - k) else 0) := by
            intro k hk
            have := Finset.mem_range.1 hk
            split_ifs
            · rw [show J + 1 - 1 - k = (J - 1 - k) + 1 by omega, pow_succ]; ring
            · rfl
          rw [Finset.sum_range_succ, Finset.sum_congr rfl h2, ← Finset.mul_sum, ite_eq_left h1, show J + 1 - t = (J - t) + 1 by omega, pow_succ, ← ih t h1]
          simp; ring
    rw [Finset.sum_range_succ, ite_eq_left h, ← key J t h]
    congr 1
    · refine Finset.sum_congr rfl fun k hk => ?_
      rw [many, ite_eq_left (Finset.mem_range.1 hk)]
    · simp [many]

instance : IsFiniteMeasure (cases J) := by
  refine ⟨?_⟩
  simp only [cases, FunLike.coe_sum, Finset.sum_apply, smul_apply, smul_eq_mul]
  exact ENNReal.sum_lt_top.2 fun k _ => ENNReal.mul_lt_top (ENNReal.natCast_lt_top _) (measure_lt_top _ _)

lemma cases_set (S : Set ℕ) (g : ℕ → ℝ≥0∞) : ∫⁻ ω in S, g ω ∂cases J = ∑ k ∈ Finset.range (J + 1), if k ∈ S then many J k * g k else 0 := by
  rw [← lintegral_indicator (MeasurableSet.of_discrete), cases, lintegral_finsetSum_measure]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [lintegral_smul_measure, lintegral_dirac]
  by_cases h : k ∈ S <;> simp [h]

lemma cases_apply (S : Set ℕ) : cases J S = ∑ k ∈ Finset.range (J + 1), if k ∈ S then (many J k : ℝ≥0∞) else 0 := by
  rw [← setLIntegral_one, cases_set]; simp

lemma cases_tail {t : ℕ} (h : t ≤ J) : cases J {ω | t ≤ ω} = 2 ^ (J - t) := by
  rw [cases_apply]
  have := congrArg (Nat.cast (R := ℝ≥0∞)) (many_tail J t h)
  push_cast at this
  rw [← this]
  refine Finset.sum_congr rfl fun k _ => ?_
  by_cases h1 : t ≤ k <;> simp [h1]

lemma cases_one {i : ℕ} (h : i ≤ J) : cases J {ω | ω = i} = many J i := by
  refine (cases_apply _).trans ((Finset.sum_eq_single i (fun k _ hk => ite_eq_right (show k ∉ {ω | ω = i} from hk))
    fun h1 => absurd (Finset.mem_range.2 (by omega)) h1).trans (ite_eq_left (show i ∈ {ω | ω = i} from rfl)))

lemma ofNat_val {t : ℕ} (h : t ≤ J) : (Fin.ofNat (J + 1) t).val = t := Nat.mod_eq_of_lt (by omega)

lemma path_length (t : ℕ) : (path J t).length = t := by
  induction t with
  | zero => rfl
  | succ t ih => simp [path, ih]

lemma path_tries (i : Fin (J + 1)) : ∀ t ≤ J, tries i (path J t) = if i.val < t then 1 else 0
  | 0, _ => by simp [path, tries]
  | t + 1, h => by
    rw [path, tries, path_tries i t (by omega)]
    dsimp only
    have h1 := ofNat_val (J := J) (t := t) (by omega)
    have h2 : Fin.ofNat (J + 1) t = i ↔ t = i.val := by rw [Fin.ext_iff, h1]
    simp only [h2]
    split_ifs <;> omega

lemma path_fits (ω : ℕ) : ∀ t ≤ J, fits (free J) ω (path J t) ↔ t ≤ ω
  | 0, _ => by simp [path, fits]
  | t + 1, h => by
    rw [path, fits, path_fits ω t (by omega)]
    simp only [free, ofNat_val (J := J) (t := t) (by omega), decide_eq_false_iff_not]
    omega

lemma path_set {t : ℕ} (h : t ≤ J) : {ω | fits (free J) ω (path J t)} = {ω | t ≤ ω} := by ext ω; exact path_fits ω t h

lemma hy (i : Fin (J + 1)) (k : ℕ) : Measurable (free J i k) := measurable_of_countable _

/-- Once a skill has come up free, going on with it loses nothing and never stops. -/
lemma once_free {i : Fin (J + 1)} : ∀ n H, tries i H ≠ 0 → H.head? ≠ some (i, false) → (∀ ω, fits (free J) ω H → free J i 0 ω = true) →
    cost (cases J) (free J) (toll J) (once J i) n H = 0 ∧ lasts (cases J) (free J) (once J i) n H = cases J {ω | fits (free J) ω H}
  | 0, H, _, _, _ => ⟨rfl, rfl⟩
  | n + 1, H, h1, h2, h3 => by
    have h4 : ∀ o, cost (cases J) (free J) (toll J) (once J i) n ((i, o) :: H) = 0 ∧
        lasts (cases J) (free J) (once J i) n ((i, o) :: H) = cases J {ω | fits (free J) ω ((i, o) :: H)} := by
      intro o
      cases o with
      | true => exact once_free n _ (by simp [tries]) (by simp) fun ω hω => h3 ω hω.1
      | false =>
        have h5 : {ω | fits (free J) ω ((i, false) :: H)} = ∅ := by
          ext ω; simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
          intro hω; have h6 := h3 ω hω.1; have h7 := hω.2; simp only [free] at h6 h7; rw [h6] at h7; exact Bool.noConfusion h7
        have h6 : cases J {ω | fits (free J) ω ((i, false) :: H)} = 0 := by rw [h5]; simp
        have hB : ∀ (i : Fin (J + 1)) k ω, toll J i k ω ≤ ⊤ := fun _ _ _ => le_top
        refine ⟨le_antisymm ((cost_le hy hB _ n _).trans (by rw [h6]; simp)) zero_le, ?_⟩
        rw [h6]; exact le_antisymm ((lasts_le hy _ n _).trans h6.le) zero_le
    rw [cost, lasts, once, ite_eq_right h2]
    dsimp only
    refine ⟨?_, ?_⟩
    · rw [tsum_eq_zero_iff.2 fun o => (h4 o).1, add_zero]
      refine setLIntegral_eq_zero (fits_meas hy _) fun ω hω => ?_
      have h5 := h3 ω hω
      simp only [free, decide_eq_true_eq] at h5
      simp only [toll]
      split_ifs with h6 h7 h7
      · exact absurd h7.1 h1
      · rfl
      · rfl
      · exact absurd ⟨h1, h5.resolve_left h6⟩ h7
    · rw [tsum_congr fun o => (h4 o).2]
      have := split_outcome (μ := cases J) hy H i fun _ => 1
      simpa using this

lemma toll_mean {i : Fin (J + 1)} {t : ℕ} (ht : t ≤ J) :
    ∫⁻ ω in {ω | fits (free J) ω (path J t)}, toll J i 0 ω ∂cases J = if i.val = J then 4 * 2 ^ J else 2 ^ i.val * 2 ^ (J - t) := by
  rw [path_set ht]
  split_ifs with h
  · rw [cases_set, Finset.sum_eq_single J]
    · rw [ite_eq_left (show J ∈ {ω | t ≤ ω} from ht)]; simp [toll, h, many]
    · intro k _ hk; simp [toll, h, hk]
    · intro h1; exact absurd (Finset.mem_range.2 (by omega)) h1
  · have : ∀ ω, toll J i 0 ω = 2 ^ i.val := fun ω => by simp [toll, h]
    simp_rw [this]; rw [setLIntegral_const, cases_tail ht]

/-- Trying skill `i` when `0, ..., t - 1` have failed: what it costs and how often it settles the life. -/
lemma once_path {i : Fin (J + 1)} {t n : ℕ} (ht : t ≤ J) (hi : t ≤ i.val) :
    cost (cases J) (free J) (toll J) (once J i) (n + 2) (path J t) = (if i.val = J then 4 * 2 ^ J else 2 ^ i.val * 2 ^ (J - t)) ∧
      lasts (cases J) (free J) (once J i) (n + 2) (path J t) = (if i.val = J then 2 ^ (J - t) else (many J i : ℝ≥0∞)) := by
  have hhead : (path J t).head? ≠ some (i, false) := by
    cases t with
    | zero => simp [path]
    | succ t =>
      simp only [path, List.head?_cons, ne_eq, Option.some.injEq, Prod.mk.injEq, and_true]
      intro h; have := congrArg Fin.val h; rw [ofNat_val (by omega)] at this; omega
  have h0 : tries i (path J t) = 0 := by rw [path_tries i t ht]; exact ite_eq_right (by omega)
  have ht' := once_free (J := J) (i := i) (n + 1) ((i, true) :: path J t) (by simp [tries]) (by simp) fun ω hω => hω.2
  have hs : cases J {ω | fits (free J) ω ((i, true) :: path J t)} = if i.val = J then 2 ^ (J - t) else (many J i : ℝ≥0∞) := by
    split_ifs with h
    · rw [← cases_tail ht]; congr 1; ext ω; simp only [fits, Set.mem_ofPred_eq, path_fits ω t ht, free, h, true_or, decide_true, and_true]
    · rw [← cases_one (J := J) (i := i.val) (by omega)]; congr 1; ext ω
      simp only [fits, Set.mem_ofPred_eq, path_fits ω t ht, free, h, false_or, decide_eq_true_eq]
      constructor
      · exact fun h => h.2
      · intro h; exact ⟨by omega, h⟩
  constructor
  · rw [cost, once, ite_eq_right hhead]; dsimp only
    rw [h0, toll_mean ht, tsum_bool, ht'.1]; simp [cost, once]
  · rw [lasts, once, ite_eq_right hhead]; dsimp only
    rw [tsum_bool, ht'.2, hs]; simp [lasts, once]

/-- A skill that has failed settles nothing. -/
lemma once_failed {i : Fin (J + 1)} {t n : ℕ} (ht : t ≤ J) (hi : i.val < t) : lasts (cases J) (free J) (once J i) (n + 2) (path J t) = 0 := by
  rw [lasts, once]
  split
  · rfl
  · rename_i j hj
    split_ifs at hj
    obtain rfl : i = j := Option.some.inj hj
    have h1 : {ω | fits (free J) ω ((i, true) :: path J t)} = ∅ := by
      ext ω; simp only [fits, Set.mem_ofPred_eq, path_fits ω t ht, free, decide_eq_true_eq, Set.mem_empty_iff_false, iff_false]; omega
    rw [tsum_bool, le_antisymm ((lasts_le hy _ (n + 1) ((i, true) :: path J t)).trans (by rw [h1]; simp)) zero_le]
    simp [lasts, once]

/-- The last skill. -/
def sure (J : ℕ) : Fin (J + 1) := ⟨J, by omega⟩

/-- Try one skill until it is settled, whichever; or go on with the last for ever. -/
def library (J : ℕ) : Set (Campaign (Fin (J + 1)) Bool) := insert (fun _ => some (sure J)) (Set.range (once J))

variable {N : ℕ} {P : List (Fin (J + 1) × Bool) → Campaign (Fin (J + 1)) Bool}

/-- The rule of least price tries the skills in turn. -/
lemma picks (hP : Greedy (cases J) (free J) (toll J) N (library J) 1 P) (hL : ∀ H, P H ∈ library J) (hN : J + 2 ≤ N) {t : ℕ} (ht : t < J) :
    P (path J t) = once J (Fin.ofNat (J + 1) t) := by
  have hv := ofNat_val (J := J) (t := t) ht.le
  obtain ⟨n, hn⟩ : ∃ n, N - (path J t).length = n + 2 := ⟨N - t - 2, by rw [path_length]; omega⟩
  have hl : (path J t).length < N := by rw [path_length]; omega
  have he := hP.ends _ hl (by rw [path_set ht.le, cases_tail ht.le]; exact pow_ne_zero _ two_ne_zero)
  have hb := hP.best _ hl (once J (Fin.ofNat (J + 1) t)) (Set.mem_insert_of_mem _ ⟨_, rfl⟩)
  rw [hn] at he hb
  obtain ⟨hc, hs⟩ := once_path (J := J) (i := Fin.ofNat (J + 1) t) (n := n) ht.le hv.ge
  rw [hv, ite_eq_right ht.ne] at hc hs
  rw [hc, hs, one_mul, many, ite_eq_left ht] at hb
  -- the last skill is dearer
  have hlast : ∀ C l : ℝ≥0∞, 4 * 2 ^ J ≤ C → l ≤ 2 ^ (J - t) → ¬ C * ((2 ^ (J - 1 - t) : ℕ) : ℝ≥0∞) ≤ 2 ^ t * 2 ^ (J - t) * l := by
    intro C l h1 h2 h3
    have h4 := (mul_le_mul_left h1 _).trans (h3.trans (mul_le_mul_right h2 _))
    have h5 : 4 * 2 ^ J * 2 ^ (J - 1 - t) ≤ 2 ^ t * 2 ^ (J - t) * 2 ^ (J - t) := by exact_mod_cast h4
    rw [← pow_add, show t + (J - t) = J by omega, show J - t = (J - 1 - t) + 1 by omega, pow_succ] at h5
    have := Nat.pos_of_ne_zero (pow_ne_zero J two_ne_zero); have := Nat.pos_of_ne_zero (pow_ne_zero (J - 1 - t) two_ne_zero)
    nlinarith [Nat.mul_pos ‹0 < 2 ^ J› ‹0 < 2 ^ (J - 1 - t)›]
  rcases hL (path J t) with h | ⟨i, h⟩
  · exfalso
    rw [h] at hb
    refine hlast _ _ ?_ ((lasts_le hy _ _ _).trans (by rw [path_set ht.le, cases_tail ht.le])) hb
    rw [cost]; dsimp only
    refine le_trans (le_of_eq ?_) le_self_add
    rw [path_tries _ t ht.le, ite_eq_right (by simp [sure]; omega), toll_mean ht.le, ite_eq_left (show (sure J).val = J from rfl)]
  · rw [← h] at hb he ⊢
    rcases Nat.lt_or_ge i.val t with h1 | h1
    · exact absurd (once_failed ht.le h1) he
    obtain ⟨hc', hs'⟩ := once_path (J := J) (i := i) (n := n) ht.le h1
    by_cases h2 : i.val = J
    · rw [ite_eq_left h2] at hc' hs'
      exact absurd hb (hlast _ _ hc'.ge hs'.le)
    rw [ite_eq_right h2] at hc' hs'
    rw [hc', hs', many, ite_eq_left (by omega)] at hb
    have h5 : 2 ^ i.val * 2 ^ (J - t) * 2 ^ (J - 1 - t) ≤ 2 ^ t * 2 ^ (J - t) * 2 ^ (J - 1 - i.val) := by exact_mod_cast hb
    rw [← pow_add, ← pow_add, ← pow_add, ← pow_add, Nat.pow_le_pow_iff_right (by norm_num)] at h5
    congr 1; rw [Fin.ext_iff, hv]; omega

lemma plays (hP : Greedy (cases J) (free J) (toll J) N (library J) 1 P) (hL : ∀ H, P H ∈ library J) (hN : J + 2 ≤ N) (i0 : Fin (J + 1)) (ω : ℕ) :
    ∀ t ≤ J, t ≤ ω → hist (free J) (runs i0 P) ω t = path J t ∧ inForce P (path J t) = P (path J t)
  | 0, _, _ => ⟨rfl, rfl⟩
  | t + 1, h, hω => by
    obtain ⟨h1, h2⟩ := plays hP hL hN i0 ω t (by omega) (by omega)
    have h3 := picks hP hL hN (show t < J by omega)
    have hv := ofNat_val (J := J) (t := t) (by omega)
    have h4 : runs i0 P (path J t) = Fin.ofNat (J + 1) t := by
      rw [runs, h2, h3, once, ite_eq_right]; · rfl
      cases t with
      | zero => simp [path]
      | succ t =>
        simp only [path, List.head?_cons, Option.some.injEq, Prod.mk.injEq, and_true]
        intro h5; have := congrArg Fin.val h5; rw [hv, ofNat_val (by omega)] at this; omega
    constructor
    · rw [hist, h1, h4, path]; simp only [free, hv]; rw [decide_eq_false (by omega)]
    · rw [path, inForce, h2, h3]; simp [once]

/-- What goes wrong when the loss of a practice shows only afterwards. The library is finite and holds, for every skill, the campaign that tries it and drops it if it fails, and the
one that stays with the last skill. That one loses 4 a case. The rule of least price, whichever way it breaks ties, loses at least `J` a case. -/
theorem foreseen_needed (J : ℕ) {N : ℕ} (hN : J + 2 ≤ N) (i0 : Fin (J + 1)) :
    (∃ P, Greedy (cases J) (free J) (toll J) N (library J) 1 P ∧ ∀ H, P H ∈ library J) ∧
    ∫⁻ ω, ∑ t ∈ Finset.range N, paid (free J) (toll J) (fun _ => sure J) ω t ∂cases J = 4 * cases J Set.univ ∧
    ∀ P, Greedy (cases J) (free J) (toll J) N (library J) 1 P → (∀ H, P H ∈ library J) →
      J * cases J Set.univ ≤ ∫⁻ ω, ∑ t ∈ Finset.range N, paid (free J) (toll J) (runs i0 P) ω t ∂cases J := by
  have hu : cases J Set.univ = 2 ^ J := by
    rw [← Nat.sub_zero J, ← cases_tail (Nat.zero_le _)]; congr 1; ext; simp
  refine ⟨greedy_finite ((Set.finite_range _).insert _) (Set.mem_insert _ _) hy, ?_, fun P hP hL => ?_⟩
  · have h1 : ∀ ω t, tries (sure J) (hist (free J) (fun _ => sure J) ω t) = t := by
      intro ω t; induction t with
      | zero => rfl
      | succ t ih => rw [tries_step, ih, ite_eq_left rfl]
    have h2 : ∀ ω t, paid (free J) (toll J) (fun _ => sure J) ω t = if t = 0 then toll J (sure J) 0 ω else 0 := by
      intro ω t; rw [paid, h1]; split_ifs with h
      · rw [h]
      · simp [toll, sure, h]
    simp_rw [h2]
    rw [show (fun ω => ∑ t ∈ Finset.range N, if t = 0 then toll J (sure J) 0 ω else 0) = fun ω => toll J (sure J) 0 ω by
      funext ω; rw [Finset.sum_eq_single 0 (fun t _ ht => ite_eq_right ht) (fun h => absurd (Finset.mem_range.2 (by omega)) h), ite_eq_left rfl]]
    have := toll_mean (J := J) (i := sure J) (Nat.zero_le J)
    rw [ite_eq_left (show (sure J).val = J from rfl)] at this
    simpa [path, fits, hu] using this
  · calc (J : ℝ≥0∞) * cases J Set.univ = ∑ t ∈ Finset.range J, ∫⁻ _ω in {ω | t ≤ ω}, 2 ^ t ∂cases J := by
          rw [hu, Finset.sum_congr rfl fun t ht => show ∫⁻ _ω in {ω | t ≤ ω}, 2 ^ t ∂cases J = 2 ^ J by
            rw [setLIntegral_const, cases_tail (Finset.mem_range.1 ht).le, ← pow_add]; congr 1; have := Finset.mem_range.1 ht; omega]
          simp
      _ ≤ ∑ t ∈ Finset.range J, ∫⁻ ω, paid (free J) (toll J) (runs i0 P) ω t ∂cases J := Finset.sum_le_sum fun t ht => by
          have ht' := Finset.mem_range.1 ht
          refine (setLIntegral_mono' MeasurableSet.of_discrete fun ω hω => ?_).trans (setLIntegral_le_lintegral {ω | t ≤ ω} _)
          obtain ⟨h1, h2⟩ := plays hP hL hN i0 ω t ht'.le hω
          have hv := ofNat_val (J := J) (t := t) ht'.le
          have h3 : runs i0 P (path J t) = Fin.ofNat (J + 1) t := by
            rw [runs, h2, picks hP hL hN ht', once, ite_eq_right]; · rfl
            cases t with
            | zero => simp [path]
            | succ t =>
              simp only [path, List.head?_cons, Option.some.injEq, Prod.mk.injEq, and_true]
              intro h5; have := congrArg Fin.val h5; rw [hv, ofNat_val (by omega)] at this; omega
          rw [paid, h1, h3, path_tries _ t ht'.le, ite_eq_right (by omega)]
          simp only [toll, hv]; rw [ite_eq_right ht'.ne]; simp
      _ = ∫⁻ ω, ∑ t ∈ Finset.range J, paid (free J) (toll J) (runs i0 P) ω t ∂cases J := (lintegral_finsetSum _ fun _ _ => measurable_of_countable _).symm
      _ ≤ _ := lintegral_mono fun ω => Finset.sum_le_sum_of_subset (Finset.range_mono (by omega))

end Surprise


/-! #### Noise, and independent skills whose practice may harm -/

section Noise
variable {Ω I O : Type*} [MeasurableSpace Ω] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O]
variable {μ : Measure Ω} [IsFiniteMeasure μ] {y : I → ℕ → Ω → O} {f g : I → ℕ → Ω → ℝ≥0∞} {N : ℕ}

/-- After every history the next practice of every skill loses the same in the mean under `g` as under `f`. -/
def SameMean (μ : Measure Ω) (y : I → ℕ → Ω → O) (g f : I → ℕ → Ω → ℝ≥0∞) : Prop :=
  ∀ H i, ∫⁻ ω in {ω | fits y ω H}, g i (tries i H) ω ∂μ = ∫⁻ ω in {ω | fits y ω H}, f i (tries i H) ω ∂μ

lemma cost_same (h : SameMean μ y g f) (π : Campaign I O) : ∀ n H, cost μ y g π n H = cost μ y f π n H
  | 0, _ => rfl
  | n + 1, H => by
    rw [cost, cost]
    cases π H with
    | none => rfl
    | some i => dsimp only; rw [h H i, tsum_congr fun o => cost_same h π n _]

lemma risk_same (h : SameMean μ y g f) (p : List (I × O) → I → ℝ≥0∞) : ∀ n H, risk μ y g p n H = risk μ y f p n H
  | 0, _ => rfl
  | n + 1, H => by
    rw [risk, risk]
    exact Finset.sum_congr rfl fun i _ => by rw [h H i, tsum_congr fun o => risk_same h p n _]

/-- Only the mean loss `f` of the next practice need be known beforehand, if the mean does not hang on what other skills have shown. What a practice loses may then be as noisy as it likes. -/
theorem campaign_noise [Finite O] [Nonempty I] (hy : ∀ i k, Measurable (y i k)) (hgm : ∀ i k, Measurable (g i k)) (hfm : ∀ i k, Measurable (f i k)) (hf : Foreseen y f)
    (h : SameMean μ y g f) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i k ω, f i k ω ≤ B) (i0 : I) : ∃ P, Greedy μ y g N Set.univ 1 P ∧ ∀ σ : List (I × O) → I,
      ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g (runs i0 P) ω t ∂μ ≤ 4 * ∫⁻ ω, ∑ t ∈ Finset.range N, paid y g σ ω t ∂μ := by
  obtain ⟨P, hP, h2⟩ := campaign_four (μ := μ) (N := N) hy hfm hf hBt hB i0
  refine ⟨P, ⟨hP.starts, hP.ends, fun H hH π hπ => by rw [cost_same h, cost_same h]; exact hP.best H hH π hπ⟩, fun σ => ?_⟩
  have h3 := h2 σ
  rw [← risk_eq hy hfm, ← risk_eq hy hfm] at h3
  rwa [← risk_eq hy hgm, ← risk_eq hy hgm, risk_same h, risk_same h]

end Noise

section Independent
variable {I O : Type*} [Fintype I] [MeasurableSpace O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B}
  [MeasurableSingletonClass O] [Countable O]

lemma about_pre (i : I) (ω : ∀ i, E i) : ∀ H : List (I × O), fits (shows A) ω H → about i H = pre (A i) (ω i) (tries i H)
  | [], _ => rfl
  | (j, o) :: H, h => by
    have ih := about_pre i ω H h.1
    by_cases hj : j = i
    · subst hj
      rw [about_self, tries]; dsimp only; rw [ite_eq_left rfl, pre, ← ih]
      congr 1; exact h.2.symm
    · rw [about_other hj, tries]; dsimp only; rw [ite_eq_right hj, ih]; rfl

/-- The mean loss of practice `k`, told by what the skill itself has shown. -/
noncomputable def meanLoss (A : ∀ i, Skill (E i) O B) (i : I) (k : ℕ) (ω : ∀ i, E i) : ℝ≥0∞ := ENNReal.ofReal ((A i).avg (pre (A i) (ω i) k) ((A i).loss k))

/-- `N` episodes, independent skills, any courses: practice may harm as much as it likes. The agent that always runs a campaign of least price loses at most four times what any
agent loses. Loss counts from `0`, not from the best practice of the world. -/
theorem campaign_independent [Finite O] [Nonempty I] (hB : 0 ≤ B) (N : ℕ) (i0 : I) :
    ∃ P, Greedy (prior A) (shows A) (fun i k ω => ENNReal.ofReal (loses A i k ω)) N Set.univ 1 P ∧
      ∀ σ : List (I × O) → I, ∑ t ∈ Finset.range N, lossAt A (runs i0 P) t ≤ 4 * ∑ t ∈ Finset.range N, lossAt A σ t := by
  have hy : ∀ i k, Measurable (shows A i k) := fun i k => ((A i).out_meas k).comp (measurable_pi_apply i)
  have hgm : ∀ i k, Measurable fun ω => ENNReal.ofReal (loses A i k ω) := fun i k => (((A i).loss_meas k).comp (measurable_pi_apply i)).ennreal_ofReal
  have hn : ∀ i k, Nice ((A i).loss k) := fun i k => ⟨(A i).loss_meas k, B, fun e => by rw [abs_of_nonneg ((A i).loss_nonneg k e)]; exact (A i).loss_le k e⟩
  have hav : ∀ i h k, 0 ≤ (A i).avg h ((A i).loss k) ∧ (A i).avg h ((A i).loss k) ≤ B := by
    intro i h k
    have h1 := Skill.avg_le (A := A i) (hn i k) (Nice.const 0) hB (fun e => by simpa using (A i).loss_le k e) h
    have h2 := Skill.avg_le (A := A i) (Nice.const 0) (hn i k) le_rfl (fun e => by simpa using (A i).loss_nonneg k e) h
    have h3 := Skill.avg_const (A := A i) le_rfl h
    constructor <;> linarith [h3.1, h3.2]
  have hpre : ∀ i k, @Measurable _ _ _ ⊤ fun ω : ∀ i, E i => pre (A i) (ω i) k := by
    let _ : MeasurableSpace (List O) := ⊤
    intro i k
    induction k with
    | zero => exact measurable_const
    | succ k ih =>
      have h1 : Measurable fun q : List O × O => q.2 :: q.1 := measurable_of_countable _
      exact h1.comp (ih.prodMk (hy i k))
  have hfm : ∀ i k, Measurable (meanLoss A i k) := by
    intro i k
    let _ : MeasurableSpace (List O) := ⊤
    have h1 : Measurable fun h : List O => ENNReal.ofReal ((A i).avg h ((A i).loss k)) := fun _ _ => trivial
    exact h1.comp (hpre i k)
  have hf : Foreseen (shows A) (meanLoss A) := fun H i ω ω' h h' => by rw [meanLoss, meanLoss, ← about_pre i ω H h, ← about_pre i ω' H h']
  have hs : SameMean (prior A) (shows A) (fun i k ω => ENNReal.ofReal (loses A i k ω)) (meanLoss A) := by
    intro H i
    have hset : {ω | fits (shows A) ω H} = Set.pi Set.univ fun j => (A j).at_ (about j H) := by ext ω; exact fits_iff ω H
    have h1 : ∫⁻ ω in {ω | fits (shows A) ω H}, meanLoss A i (tries i H) ω ∂prior A =
        ENNReal.ofReal ((A i).avg (about i H) ((A i).loss (tries i H))) * prior A {ω | fits (shows A) ω H} := by
      rw [← setLIntegral_const]
      exact setLIntegral_congr_fun (fits_meas hy H) fun ω hω => by rw [meanLoss, ← about_pre i ω H hω]
    rw [h1, ← ofReal_integral_eq_lintegral_ofReal, hset]
    · have := box_integral (A := A) H i (hn i (tries i H))
      change ENNReal.ofReal (∫ ω in _, (A i).loss (tries i H) (ω i) ∂prior A) = _
      rw [this, ENNReal.ofReal_mul measureReal_nonneg, Measure.real, ENNReal.ofReal_toReal (measure_ne_top _ _), mul_comm]
    · exact Integrable.integrableOn (Nice.int ⟨((A i).loss_meas _).comp (measurable_pi_apply i), B, fun ω => by
        rw [loses, abs_of_nonneg ((A i).loss_nonneg _ _)]; exact (A i).loss_le _ _⟩)
    · exact ae_of_all _ fun ω => (A i).loss_nonneg _ _
  obtain ⟨P, hP, h2⟩ := campaign_noise (μ := prior A) (N := N) hy hgm hfm hf hs (B := ENNReal.ofReal B) ENNReal.ofReal_ne_top
    (fun i k ω => ENNReal.ofReal_le_ofReal (hav i _ k).2) i0
  refine ⟨P, hP, fun σ => ?_⟩
  have hsum : ∀ σ : List (I × O) → I, ∫⁻ ω, ∑ t ∈ Finset.range N, paid (shows A) (fun i k ω => ENNReal.ofReal (loses A i k ω)) σ ω t ∂prior A =
      ENNReal.ofReal (∑ t ∈ Finset.range N, lossAt A σ t) := by
    intro σ
    have hpn : ∀ t, Nice (paid (shows A) (loses A) σ · t) := fun t => hist_nice (F := fun H ω => loses A (σ H) (tries (σ H) H) ω) (C := B) σ t
      (fun H => ((A _).loss_meas _).comp (measurable_pi_apply _)) fun H ω => by rw [loses, abs_of_nonneg ((A _).loss_nonneg _ _)]; exact (A _).loss_le _ _
    change ∫⁻ ω, ∑ t ∈ Finset.range N, ENNReal.ofReal (paid (shows A) (loses A) σ ω t) ∂prior A = _
    rw [lintegral_finsetSum' _ fun t _ => (hpn t).1.ennreal_ofReal.aemeasurable, ENNReal.ofReal_sum_of_nonneg fun t _ => (lossAt_mem σ t).1]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [lossAt, ofReal_integral_eq_lintegral_ofReal (hpn t).int (ae_of_all _ fun ω => (A _).loss_nonneg _ _)]
  have h3 := h2 σ
  rw [hsum, hsum, show (4 : ℝ≥0∞) = ENNReal.ofReal 4 by simp, ← ENNReal.ofReal_mul (by norm_num)] at h3
  exact (ENNReal.ofReal_le_ofReal_iff (mul_nonneg (by norm_num) (Finset.sum_nonneg fun t _ => (lossAt_mem σ t).1))).1 h3

end Independent

end Practice
end Bamdp

#print axioms Bamdp.Practice.campaign_ratio
#print axioms Bamdp.Practice.campaign_rough
#print axioms Bamdp.Practice.greedy_finite
#print axioms Bamdp.Practice.greedy_exists
#print axioms Bamdp.Practice.campaign_four
#print axioms Bamdp.Practice.campaign_noise
#print axioms Bamdp.Practice.campaign_independent
#print axioms Bamdp.Practice.Surprise.foreseen_needed
