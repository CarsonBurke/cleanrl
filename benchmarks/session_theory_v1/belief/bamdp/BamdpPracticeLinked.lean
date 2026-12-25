import BamdpPracticeCampaign

/-!
# Practice when any action may change everything

In the three files before this one a practice moves its own skill only, or what it shows does not depend on the others. A network shared by all skills breaks that. Here a `Process` is any controlled process with a
hidden world `θ`: what a practice shows and what it loses may depend on the whole history, on every skill practised. The rule is the one of `BamdpPracticeCampaign`: run a campaign of least price, which is its
expected loss divided by the chance that it lasts to episode `N`, and when it stops choose anew (`Greedy`; `greedy_exists`, `greedy_finite`). `ρ` is the factor to which the price is least; read `ρ = 1`.

**What the bound needs.** Only that one can start over.
* `linked_ratio`: if from every history, for every budget `c`, some campaign costs at most `c` and lasts at least as often as a loss with law `κ θ` stays below `c`, the rule loses at most `4 ρ` times the mean of `κ`.
* `follow_ratio`: this holds if any other agent can be followed from any history (`Follows`): there is a way to do what it does from the start of its life, reading own outcomes as its outcomes. Steps
  of recovery are allowed. The rule loses at most `4 ρ` times (what the other agent is charged, and the cost `e` of one recovery). However often the rule starts anew, `e` counts once.
* For a `Learner`, whose state (say, weights) is moved by every practice, with a loss known in the mean from the state:
  `restart`, `reset_button`: skills act on each other in any way at all, but the learner can put its first weights back for a fee `e`: `4 ρ (loss of any agent + e)`.
  `never_back`: no way back, but practice never sets the learner back in some order of its states: `4 ρ (l (loss of any agent) + N d)`, if a higher state loses at most `l` times as much and `d` per episode.
  `catch_up`: both in one. `lifting_four`: an instance, skills that lift each other's level, where whether a practice shows anything depends on what else was practised; factor 4.
* `no_way_back`: something of the sort is needed. Two episodes, two actions, all losses known beforehand: the rule loses at least `1 + R / 2` where another agent loses 3, for any `R`.

**Large losses that nothing announces.**
* `rollout`: the logarithm of `Surprise.foreseen_needed` is not forced on every rule. One that picks from a library of agents the one with the least expected loss to the end of the life, afresh in every episode, loses at
  most what any of them loses, for any process. But the good agent must be in the library as a whole. In the library of
  `foreseen_needed` it is.
* `cap_fails`: counting losses only up to the budget does not help. In one episode a practice that loses `R` with chance 1/2 gets the price 0, and is taken before one that loses 1.
* `table_log`: the logarithm is forced on every rule that reads one practice at a time, that is, acts on the chance of each outcome and the expected loss of single practices, whatever price it makes of them, capped or not:
  for some process it loses at least `J / 2` against at most 2, with a rare loss of `J 2^J`.

**Against the best practice of the world.**
* `floor_known`, `restart_floor`: if the loss of the best practice is known up to `s`, the bound holds above it, with `N s` added to the loss of the other agent.
* `floor_log`: if it is not known, no constant for rules that read one practice at a time, even if every loss is known beforehand: at least `J / 2` against at most 3 above the best practice, with `N ≥ J + J 2^J`.

What it does not say.
* `Follows` asks that the charge of a step covers the expected loss of the answer after every own history. In a `Learner` the mean loss is known from the state; a loss that depends on the hidden world beyond that
  is covered only by `rollout`, or by a charge that bounds it.
* `restart` needs the first state back exactly. Nothing is said about how to find the campaigns: `Greedy` ranges over all of them in these theorems, and `linked_ratio` over a library that holds the ones needed.
* `rollout` says nothing about cost: with all agents in the library it is the Bayes optimum itself.
* `table_log` and `floor_log` are for rules without lots that read campaigns of one practice. For longer ones the special set of tests would have to be larger; not proved. `J` is about the logarithm of the rare
  loss (`table_log`) or of the life (`floor_log`). Whether the least price over all campaigns has a constant above an unknown best practice is open here.

No claim that anything here is new. The proof of `linked_ratio` is that of `campaign_ratio`. `table_log` uses the usual hiding argument for tests that are parities.
-/

open MeasureTheory Filter Topology
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice

/-! ### Any controlled process -/

/-- Episodes in an unknown world `θ`. What a practice shows has a law `p`, and what it loses in the mean is `g`; both may depend on everything done before, on any skill. -/
structure Process (Θ I O : Type*) [MeasurableSpace Θ] where
  p : I → List (I × O) → Θ → O → ℝ≥0∞
  g : I → List (I × O) → Θ → ℝ≥0∞
  p_meas : ∀ i H o, Measurable fun θ => p i H θ o
  g_meas : ∀ i H, Measurable (g i H)
  p_one : ∀ i H θ, ∑' o, p i H θ o = 1

namespace Process
variable {Θ I O : Type*} [MeasurableSpace Θ] (X : Process Θ I O) (μ : Measure Θ)

/-- Chance of the outcomes in `H` in world `θ`, if the skills in `H` are practised. -/
noncomputable def like : List (I × O) → Θ → ℝ≥0∞
  | [], _ => 1
  | e :: H, θ => like H θ * X.p e.1 H θ e.2

/-- Chance of `H`. -/
noncomputable def mass (H : List (I × O)) : ℝ≥0∞ := ∫⁻ θ, X.like H θ ∂μ

/-- Expected loss of practising `i` after `H`, times the chance of `H`. -/
noncomputable def toll (i : I) (H : List (I × O)) : ℝ≥0∞ := ∫⁻ θ, X.like H θ * X.g i H θ ∂μ

/-- Expected loss of agent `r` over `n` more episodes after `H`, times the chance of `H`. -/
noncomputable def play (r : List (I × O) → I) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => X.toll μ (r H) H + ∑' o, play r n ((r H, o) :: H)

/-- The same for a campaign, until it stops. -/
noncomputable def cost (π : Campaign I O) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => match π H with
    | none => 0
    | some i => X.toll μ i H + ∑' o, cost π n ((i, o) :: H)

/-- Chance of `H` and that the campaign then lasts `n` episodes. -/
noncomputable def lasts (π : Campaign I O) : ℕ → List (I × O) → ℝ≥0∞
  | 0, H => X.mass μ H
  | n + 1, H => match π H with
    | none => 0
    | some i => ∑' o, lasts π n ((i, o) :: H)

/-- `P` names, within a factor `ρ`, a campaign of least price: expected loss divided by the chance that it lasts to episode `N`. -/
structure Greedy (N : ℕ) (Lib : Set (Campaign I O)) (ρ : ℝ≥0∞) (P : List (I × O) → Campaign I O) : Prop where
  starts : ∀ H, P H H ≠ none
  ends : ∀ H, H.length < N → X.mass μ H ≠ 0 → X.lasts μ (P H) (N - H.length) H ≠ 0
  best : ∀ H, H.length < N → ∀ π ∈ Lib, X.cost μ (P H) (N - H.length) H * X.lasts μ π (N - H.length) H ≤
    ρ * (X.cost μ π (N - H.length) H * X.lasts μ (P H) (N - H.length) H)

variable {X μ} [Countable O]

lemma like_meas : ∀ H, Measurable (X.like H)
  | [] => measurable_const
  | _ :: H => (like_meas H).mul (X.p_meas _ _ _)

/-- Averages over the next outcome. -/
lemma split (i : I) (H : List (I × O)) {φ : Θ → ℝ≥0∞} (hφ : Measurable φ) :
    ∑' o, ∫⁻ θ, X.like ((i, o) :: H) θ * φ θ ∂μ = ∫⁻ θ, X.like H θ * φ θ ∂μ := by
  rw [← lintegral_tsum (f := fun o θ => X.like ((i, o) :: H) θ * φ θ) fun o => ((like_meas _).mul hφ).aemeasurable]
  refine lintegral_congr fun θ => ?_
  simp only [like]
  rw [ENNReal.tsum_mul_right, ENNReal.tsum_mul_left, X.p_one, mul_one]

lemma mass_split (i : I) (H : List (I × O)) : ∑' o, X.mass μ ((i, o) :: H) = X.mass μ H := by
  simpa [mass] using split (X := X) (μ := μ) i H (φ := fun _ => 1) measurable_const

variable [IsFiniteMeasure μ]

lemma mass_nil : X.mass μ [] = μ Set.univ := by simp [mass, like]

lemma mass_ne_top (H : List (I × O)) : X.mass μ H ≠ ⊤ := by
  induction H with
  | nil => rw [mass_nil]; exact measure_ne_top _ _
  | cons e H ih => exact ((le_tsum _ e.2).trans (mass_split e.1 H).le |>.trans_lt ih.lt_top).ne

lemma toll_le {B : ℝ≥0∞} (hB : ∀ i H θ, X.g i H θ ≤ B) (i : I) (H : List (I × O)) : X.toll μ i H ≤ B * X.mass μ H := by
  rw [mass, ← lintegral_const_mul _ (like_meas H)]
  exact lintegral_mono fun θ => by rw [mul_comm B]; exact mul_le_mul_right (hB _ _ _) _

lemma lasts_le (π : Campaign I O) : ∀ n H, X.lasts μ π n H ≤ X.mass μ H
  | 0, _ => le_rfl
  | n + 1, H => by
    rw [lasts]; split
    · exact zero_le
    · exact (tsum_le_tsum fun o => lasts_le π n _).trans (mass_split _ H).le

lemma cost_le {B : ℝ≥0∞} (hB : ∀ i H θ, X.g i H θ ≤ B) (π : Campaign I O) : ∀ n H, X.cost μ π n H ≤ n * (B * X.mass μ H)
  | 0, H => by simp [cost]
  | n + 1, H => by
    rw [cost]; split
    · exact zero_le
    · rename_i i _
      calc _ ≤ B * X.mass μ H + ∑' o, n * (B * X.mass μ ((i, o) :: H)) := add_le_add (toll_le hB _ _) (tsum_le_tsum fun o => cost_le hB π n _)
        _ = _ := by rw [ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, mass_split]; push_cast; ring

lemma play_null {B : ℝ≥0∞} (hB : ∀ i H θ, X.g i H θ ≤ B) (r : List (I × O) → I) : ∀ n H, X.mass μ H = 0 → X.play μ r n H = 0
  | 0, _, _ => rfl
  | n + 1, H, h => by
    have h1 : ∀ o, X.mass μ ((r H, o) :: H) = 0 := fun o => le_antisymm (((le_tsum _ o).trans (mass_split (r H) H).le).trans h.le) zero_le
    have h2 : X.toll μ (r H) H = 0 := le_antisymm ((toll_le hB _ _).trans (by rw [h, mul_zero])) zero_le
    rw [play, h2, tsum_eq_zero_iff.2 fun o => play_null hB r n _ (h1 o), add_zero]

/-! ### What the bound needs: starting over -/

omit [Countable O] [IsFiniteMeasure μ] in
lemma goes_on {P : List (I × O) → Campaign I O} (hP : ∀ H, P H H ≠ none) (H : List (I × O)) : inForce P H H ≠ none := by
  cases H with
  | nil => exact hP []
  | cons e H => rw [inForce]; split_ifs with h; · exact hP _
                · exact h

/-- The bound on what is still to be lost after `H`, for a level `c`. `κ θ` is a law of losses in world `θ`. -/
noncomputable def level (X : Process Θ I O) (μ : Measure Θ) (κ : Θ → Measure ℝ≥0∞) (c : ℝ≥0∞) (H : List (I × O)) : ℝ≥0∞ :=
  2 * c * X.mass μ H + 4 * ∫⁻ θ, X.like H θ * ∫⁻ x, (x - c) ∂κ θ ∂μ

/-- From every history a campaign of the library can start over: for every budget `c` one costs at most `c` in the mean and lasts, in every world mix that `H` leaves, at least as
often as `κ` has a loss below `c`. Nothing else is asked of the way in which skills act on each other. -/
def StartsOver (X : Process Θ I O) (μ : Measure Θ) (N : ℕ) (Lib : Set (Campaign I O)) (κ : Θ → Measure ℝ≥0∞) : Prop :=
  ∀ H, H.length < N → ∀ c, ∃ π ∈ Lib, X.cost μ π (N - H.length) H ≤ c * X.mass μ H ∧ ∫⁻ θ, X.like H θ * κ θ {x | x < c} ∂μ ≤ X.lasts μ π (N - H.length) H

variable {κ : Θ → Measure ℝ≥0∞} [∀ θ, IsProbabilityMeasure (κ θ)] {N : ℕ} {Lib : Set (Campaign I O)} {ρ : ℝ≥0∞} {P : List (I × O) → Campaign I O} {i0 : I}

lemma level_split (hκ : ∀ φ : ℝ≥0∞ → ℝ≥0∞, Measurable φ → Measurable fun θ => ∫⁻ x, φ x ∂κ θ) (c : ℝ≥0∞) (i : I) (H : List (I × O)) :
    ∑' o, X.level μ κ c ((i, o) :: H) = X.level μ κ c H := by
  simp only [level]
  rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, mass_split,
    split i H (φ := fun θ => ∫⁻ x, (x - c) ∂κ θ) (hκ (fun x => x - c) (measurable_id.sub measurable_const))]

lemma level_down (hκ : ∀ φ : ℝ≥0∞ → ℝ≥0∞, Measurable φ → Measurable fun θ => ∫⁻ x, φ x ∂κ θ) {a c : ℝ≥0∞} (hc : c ≠ ⊤) (hca : c ≤ a) (H : List (I × O))
    (h : 2 * ∫⁻ θ, X.like H θ * κ θ {x | x < a} ∂μ ≤ X.mass μ H) : X.level μ κ a H ≤ X.level μ κ c H := by
  obtain ⟨d, rfl⟩ := exists_add_of_le hca
  have hs : MeasurableSet {x : ℝ≥0∞ | x < c + d} := measurableSet_Iio
  have hk1 : Measurable fun θ => κ θ {x | x < c + d} := by simpa [lintegral_indicator_one hs] using hκ ({x | x < c + d}.indicator 1) (measurable_one.indicator hs)
  have hk2 : Measurable fun θ => κ θ {x | x < c + d}ᶜ := by simpa [lintegral_indicator_one hs.compl] using hκ ({x | x < c + d}ᶜ.indicator 1) (measurable_one.indicator hs.compl)
  have hx : Measurable fun θ => ∫⁻ x, (x - (c + d)) ∂κ θ := hκ (fun x => x - (c + d)) (measurable_id.sub measurable_const)
  set v := X.mass μ H with hv
  set m := ∫⁻ θ, X.like H θ * κ θ {x | x < c + d} ∂μ with hm
  set w := ∫⁻ θ, X.like H θ * κ θ {x | x < c + d}ᶜ ∂μ with hw
  have h1 : m + w = v := by
    rw [hm, hw, ← lintegral_add_left (f := fun θ => X.like H θ * κ θ {x | x < c + d}) ((like_meas H).mul hk1), hv, mass]
    exact lintegral_congr fun θ => by rw [← mul_add, measure_add_measure_compl hs, measure_univ, mul_one]
  have h2 : v ≤ 2 * w := by
    refine ENNReal.le_of_add_le_add_left (mass_ne_top (X := X) (μ := μ) H) ?_
    calc v + v = 2 * m + 2 * w := by rw [← mul_add, h1, two_mul]
      _ ≤ _ := add_le_add h le_rfl
  have h3 : ∫⁻ θ, X.like H θ * ∫⁻ x, (x - (c + d)) ∂κ θ ∂μ + d * w ≤ ∫⁻ θ, X.like H θ * ∫⁻ x, (x - c) ∂κ θ ∂μ := by
    rw [hw, ← lintegral_const_mul d (f := fun θ => X.like H θ * κ θ {x | x < c + d}ᶜ) ((like_meas H).mul hk2),
      ← lintegral_add_left (f := fun θ => X.like H θ * ∫⁻ x, (x - (c + d)) ∂κ θ) ((like_meas H).mul hx)]
    refine lintegral_mono fun θ => ?_
    dsimp only
    rw [mul_left_comm, ← mul_add]
    refine mul_le_mul_right ?_ _
    rw [← setLIntegral_const, ← lintegral_indicator hs.compl, ← lintegral_add_left (f := fun x => x - (c + d)) (measurable_id.sub measurable_const)]
    refine lintegral_mono fun x => ?_
    by_cases h4 : x < c + d
    · rw [Set.indicator_of_notMem (by simpa using h4), add_zero]; exact tsub_le_tsub_left le_self_add _
    · rw [Set.indicator_of_mem (by simpa using h4)]
      change x - (c + d) + d ≤ x - c
      rw [← tsub_tsub]; exact (tsub_add_cancel_of_le (ENNReal.le_sub_of_add_le_left hc (not_lt.1 h4))).le
  calc X.level μ κ (c + d) H = 2 * c * v + (4 * ∫⁻ θ, X.like H θ * ∫⁻ x, (x - (c + d)) ∂κ θ ∂μ + 2 * d * v) := by rw [level]; ring
    _ ≤ 2 * c * v + (4 * ∫⁻ θ, X.like H θ * ∫⁻ x, (x - (c + d)) ∂κ θ ∂μ + 2 * d * (2 * w)) := by gcongr
    _ = 2 * c * v + 4 * (∫⁻ θ, X.like H θ * ∫⁻ x, (x - (c + d)) ∂κ θ ∂μ + d * w) := by ring
    _ ≤ _ := by rw [level]; gcongr

lemma at_start (hκ : ∀ φ : ℝ≥0∞ → ℝ≥0∞, Measurable φ → Measurable fun θ => ∫⁻ x, φ x ∂κ θ) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H θ, X.g i H θ ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hS : X.StartsOver μ N Lib κ) (hP : X.Greedy μ N Lib ρ P) {n : ℕ} {G : List (I × O)} (hn : G.length + n = N) {R : ℝ≥0∞}
    (hR0 : n = 0 → R = 0) (hRv : X.mass μ G = 0 → R = 0)
    (hR : ∀ c, R + 2 * ρ * c * X.lasts μ (P G) n G ≤ X.cost μ (P G) n G + ρ * X.level μ κ c G) (c : ℝ≥0∞) : R ≤ ρ * X.level μ κ c G := by
  rcases Nat.eq_zero_or_pos n with h0 | h0
  · rw [hR0 h0]; exact zero_le
  by_cases hv : X.mass μ G = 0
  · rw [hRv hv]; exact zero_le
  have hN : G.length < N := by omega
  have hnn : N - G.length = n := by omega
  have hφ := hP.ends G hN hv
  have hbest := hP.best G hN
  have hso := hS G hN
  rw [hnn] at hφ hbest hso
  have hC : X.cost μ (P G) n G ≠ ⊤ := ((cost_le hB (P G) n G).trans_lt (ENNReal.mul_lt_top (ENNReal.natCast_lt_top n)
    (ENNReal.mul_lt_top hBt.lt_top (mass_ne_top G).lt_top))).ne
  have hφt : X.lasts μ (P G) n G ≠ ⊤ := ((lasts_le (P G) n G).trans_lt (mass_ne_top G).lt_top).ne
  have hρ0 : ρ ≠ 0 := fun h => by rw [h] at hρ; simp at hρ
  set φ := X.lasts μ (P G) n G
  set C := X.cost μ (P G) n G
  set v := X.mass μ G
  set a := C / (2 * ρ * φ) with ha
  have hd0 : 2 * ρ * φ ≠ 0 := mul_ne_zero (mul_ne_zero two_ne_zero hρ0) hφ
  have hdt : 2 * ρ * φ ≠ ⊤ := ENNReal.mul_ne_top (ENNReal.mul_ne_top ENNReal.ofNat_ne_top hρt) hφt
  have hat : a ≠ ⊤ := ENNReal.div_ne_top hC hd0
  have haC : 2 * ρ * φ * a = C := ENNReal.mul_div_cancel hd0 hdt
  have hbig : ∀ c, a ≤ c → R ≤ ρ * X.level μ κ c G := by
    intro c hc
    refine ENNReal.le_of_add_le_add_right hC ?_
    calc R + C ≤ R + 2 * ρ * c * φ := by
          rw [← haC, show 2 * ρ * c * φ = 2 * ρ * φ * c by ring]; gcongr
      _ ≤ _ := hR c
      _ = _ := add_comm _ _
  rcases le_or_gt a c with h1 | h1
  · exact hbig c h1
  refine (hbig a le_rfl).trans (mul_le_mul_right (level_down hκ h1.ne_top h1.le G ?_) ρ)
  have ha0 : a ≠ 0 := (zero_le.trans_lt h1).ne'
  obtain ⟨π, hπ, h2, h3⟩ := hso a
  set m := ∫⁻ θ, X.like G θ * κ θ {x | x < a} ∂μ
  have h4 := hbest _ hπ
  have h5 : (ρ * φ * a) * (2 * m) ≤ (ρ * φ * a) * v := by
    calc _ = C * m := by rw [← haC]; ring
      _ ≤ C * X.lasts μ π n G := by gcongr
      _ ≤ _ := h4
      _ ≤ ρ * (a * v * φ) := by gcongr
      _ = _ := by ring
  exact (ENNReal.mul_le_mul_iff_right (mul_ne_zero (mul_ne_zero hρ0 hφ) ha0) (ENNReal.mul_ne_top (ENNReal.mul_ne_top hρt hφt) hat)).1 h5

lemma along (hκ : ∀ φ : ℝ≥0∞ → ℝ≥0∞, Measurable φ → Measurable fun θ => ∫⁻ x, φ x ∂κ θ) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H θ, X.g i H θ ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hS : X.StartsOver μ N Lib κ) (hP : X.Greedy μ N Lib ρ P) : ∀ n G, G.length + n = N → ∀ c,
    X.play μ (runs i0 P) n G + 2 * ρ * c * X.lasts μ (inForce P G) n G ≤ X.cost μ (inForce P G) n G + ρ * X.level μ κ c G
  | 0, G, _, c => by
    rw [play, cost, lasts, level, zero_add, zero_add, mul_add]
    refine le_trans (le_of_eq ?_) le_self_add; ring
  | n + 1, G, hn, c => by
    obtain ⟨i, hi⟩ := Option.ne_none_iff_exists'.1 (goes_on hP.starts G)
    have hr : runs i0 P G = i := by rw [runs, hi]; rfl
    have hstep : ∀ o, X.play μ (runs i0 P) n ((i, o) :: G) + 2 * ρ * c * X.lasts μ (inForce P G) n ((i, o) :: G) ≤
        X.cost μ (inForce P G) n ((i, o) :: G) + ρ * X.level μ κ c ((i, o) :: G) := by
      intro o
      have hl : ((i, o) :: G).length + n = N := by simp; omega
      have ih := along hκ hBt hB hρ hρt hS hP n ((i, o) :: G) hl
      by_cases h1 : inForce P G ((i, o) :: G) = none
      · rw [show inForce P ((i, o) :: G) = P ((i, o) :: G) by rw [inForce, ite_eq_left h1]] at ih
        have h2 := at_start hκ hBt hB hρ hρt hS hP hl (fun h => by subst h; rfl) (fun h => play_null hB _ _ _ h) ih c
        cases n with
        | zero =>
          rw [play, cost, lasts, level, zero_add, zero_add, mul_add]
          refine le_trans (le_of_eq ?_) le_self_add; ring
        | succ n =>
          rw [show X.lasts μ (inForce P G) (n + 1) ((i, o) :: G) = 0 by rw [lasts, h1], mul_zero, add_zero]
          exact h2.trans le_add_self
      · rw [show inForce P ((i, o) :: G) = inForce P G by rw [inForce, ite_eq_right h1]] at ih
        exact ih c
    rw [play, cost, lasts, hi, hr]
    dsimp only
    rw [← ENNReal.tsum_mul_left, ← level_split hκ c i G, ← ENNReal.tsum_mul_left, add_assoc, add_assoc,
      ← CompleteLattice.summable.tsum_add CompleteLattice.summable, ← CompleteLattice.summable.tsum_add CompleteLattice.summable]
    exact add_le_add le_rfl (tsum_le_tsum hstep)

/-- Any process. If from every history a campaign can start over for losses with the law `κ`, the agent that always runs a campaign of least price loses at most `4 ρ` times the mean of `κ`. -/
theorem linked_ratio (hκ : ∀ φ : ℝ≥0∞ → ℝ≥0∞, Measurable φ → Measurable fun θ => ∫⁻ x, φ x ∂κ θ) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H θ, X.g i H θ ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hS : X.StartsOver μ N Lib κ) (hP : X.Greedy μ N Lib ρ P) (i0 : I) :
    X.play μ (runs i0 P) N [] ≤ 4 * ρ * ∫⁻ θ, ∫⁻ x, x ∂κ θ ∂μ := by
  have h := at_start hκ hBt hB hρ hρt hS hP (n := N) (G := []) (by simp) (fun h => by subst h; rfl) (fun h => play_null hB _ _ _ h)
    (along (i0 := i0) hκ hBt hB hρ hρt hS hP N [] (by simp)) 0
  refine h.trans (le_of_eq ?_)
  simp [level, like]; ring

/-! ### The rule exists -/

omit [IsFiniteMeasure μ] in
lemma cost_congr {π π' : Campaign I O} (h : ∀ G, G.length < N → π G = π' G) : ∀ n G, G.length + n = N → X.cost μ π n G = X.cost μ π' n G ∧ X.lasts μ π n G = X.lasts μ π' n G
  | 0, _, _ => ⟨rfl, rfl⟩
  | n + 1, G, hn => by
    have h1 := h G (by omega)
    rw [cost, cost, lasts, lasts, h1]
    cases π' G with
    | none => exact ⟨rfl, rfl⟩
    | some i =>
      have h2 := fun o => cost_congr h n ((i, o) :: G) (by simp; omega)
      exact ⟨by dsimp only; rw [tsum_congr fun o => (h2 o).1], by dsimp only; rw [tsum_congr fun o => (h2 o).2]⟩

lemma lasts_const (i : I) : ∀ n H, X.lasts μ (fun _ => some i) n H = X.mass μ H
  | 0, _ => rfl
  | n + 1, H => by rw [lasts]; dsimp only; rw [tsum_congr fun o => lasts_const i n _, mass_split]

theorem greedy_finite (hL : Lib.Finite) {i1 : I} (h1 : (fun _ => some i1) ∈ Lib) : ∃ P, X.Greedy μ N Lib 1 P ∧ ∀ H, P H ∈ Lib := by
  have key : ∀ H : List (I × O), ∃ π ∈ Lib, π H ≠ none ∧ (H.length < N → X.mass μ H ≠ 0 → X.lasts μ π (N - H.length) H ≠ 0) ∧
      (H.length < N → ∀ π' ∈ Lib, X.cost μ π (N - H.length) H * X.lasts μ π' (N - H.length) H ≤ X.cost μ π' (N - H.length) H * X.lasts μ π (N - H.length) H) := by
    intro H
    by_cases hv : X.mass μ H = 0
    · refine ⟨_, h1, by simp, fun _ h => absurd hv h, fun _ π' _ => ?_⟩
      rw [le_antisymm ((lasts_le π' _ H).trans hv.le) zero_le, mul_zero]; exact zero_le
    by_cases hN : H.length < N
    swap
    · exact ⟨_, h1, by simp, fun h => absurd h hN, fun h => absurd h hN⟩
    have ht : ∀ π, X.lasts μ π (N - H.length) H ≠ ⊤ := fun π => ((lasts_le π _ H).trans_lt (mass_ne_top H).lt_top).ne
    obtain ⟨π, ⟨hπ, h2⟩, hmin⟩ := Set.exists_min_image {π ∈ Lib | X.lasts μ π (N - H.length) H ≠ 0} (fun π => X.cost μ π (N - H.length) H / X.lasts μ π (N - H.length) H)
      (hL.subset fun _ h => h.1) ⟨_, h1, by rw [lasts_const]; exact hv⟩
    refine ⟨π, hπ, fun h => h2 ?_, fun _ _ => h2, fun _ π' hπ' => ?_⟩
    · obtain ⟨m, hm⟩ : ∃ m, N - H.length = m + 1 := ⟨N - H.length - 1, by omega⟩
      rw [hm, lasts, h]
    · by_cases h0 : X.lasts μ π' (N - H.length) H = 0
      · rw [h0, mul_zero]; exact zero_le
      have h3 := hmin π' ⟨hπ', h0⟩
      rwa [ENNReal.div_le_iff h2 (ht _), ← ENNReal.mul_div_right_comm, ENNReal.le_div_iff_mul_le (Or.inl h0) (Or.inl (ht _))] at h3
  choose P h0 h1 h2 h3 using key
  exact ⟨P, ⟨h1, h2, fun H hH π hπ => by rw [one_mul]; exact h3 H hH π hπ⟩, h0⟩

/-- Least price over all campaigns, with finitely many skills and outcomes. -/
theorem greedy_exists [Finite I] [Finite O] [Nonempty I] : ∃ P, X.Greedy μ N Set.univ 1 P := by
  obtain ⟨i1⟩ := ‹Nonempty I›
  have : Finite {G : List (I × O) // G.length < N} := (short_finite (I × O) N).to_subtype
  let ext : ({G : List (I × O) // G.length < N} → Option I) → Campaign I O := fun q G => if h : G.length < N then q ⟨G, h⟩ else none
  obtain ⟨P, hP, -⟩ := greedy_finite (X := X) (μ := μ) (N := N) (Lib := insert (fun _ => some i1) (Set.range ext)) ((Set.finite_range ext).insert _) (Set.mem_insert _ _)
  refine ⟨P, hP.starts, hP.ends, fun H hH π _ => ?_⟩
  obtain ⟨h1, h2⟩ := cost_congr (X := X) (μ := μ) (N := N) (π := π) (π' := ext fun G => π G) (fun G hG => by simp [ext, hG]) (N - H.length) H (by omega)
  rw [h1, h2]
  exact hP.best H hH _ (Set.mem_insert_of_mem _ ⟨fun G => π G, rfl⟩)

end Process

namespace Process
variable {Θ I O : Type*} [MeasurableSpace Θ] {X : Process Θ I O} {μ : Measure Θ}

/-! ### Following another agent -/

/-- What the agent that is followed has done, once step `i` was followed by the move `t` and `o` came out. `none`: a step of recovery, the other agent waits. -/
def heard (i : I) (t : I × Option (O → O)) (o : O) (S : List (I × O)) : List (I × O) :=
  match t.2 with
  | none => S
  | some f => (i, f o) :: S

/-- A way to do, from any history `G` of one's own, what another agent does from the start of its life. `S` is the history it would have. To its step `i` the answer is `turn i G S`: an own practice, with a
reading of the outcome as one the other agent would have seen, or a step of recovery. `u i S` is what its step is charged, `bank G S` what may still be spent on recovery, `e` its size at the start.
Nothing is asked about how skills act on each other. -/
structure Follows (X : Process Θ I O) (μ : Measure Θ) (u : I → List (I × O) → ℝ≥0∞) (e : ℝ≥0∞) where
  /-- `G` is as good as `S`. -/
  good : List (I × O) → List (I × O) → Prop
  turn : I → List (I × O) → List (I × O) → I × Option (O → O)
  bank : List (I × O) → List (I × O) → ℝ≥0∞
  start : ∀ G, (∃ θ, X.like G θ ≠ 0) → good G [] ∧ bank G [] ≤ e
  keep : ∀ i G S o, good G S → (∃ θ, X.like (((turn i G S).1, o) :: G) θ ≠ 0) → good (((turn i G S).1, o) :: G) (heard i (turn i G S) o S)
  pay : ∀ i G S, good G S → X.toll μ (turn i G S).1 G + ∑' o, bank (((turn i G S).1, o) :: G) (heard i (turn i G S) o S) * X.mass μ (((turn i G S).1, o) :: G) ≤
    (bank G S + if (turn i G S).2 = none then 0 else u i S) * X.mass μ G
  same : ∀ i G S f, good G S → (turn i G S).2 = some f → ∀ θ, X.like G θ ≠ 0 → ∀ o, (∑' o', if f o' = o then X.p (turn i G S).1 G θ o' else 0) = X.p i S θ o

variable {u : I → List (I × O) → ℝ≥0∞} {e : ℝ≥0∞} (F : X.Follows μ u e) (σ : List (I × O) → I)

/-- What `σ` has been charged. -/
noncomputable def charged (u : I → List (I × O) → ℝ≥0∞) : List (I × O) → ℝ≥0∞
  | [] => 0
  | s :: S => charged u S + u s.1 S

/-- The history that `σ` would have, if it is followed from episode `n0` on. -/
noncomputable def Follows.shadow (n0 : ℕ) : List (I × O) → List (I × O)
  | [] => []
  | s :: G => if G.length < n0 then [] else heard (σ (shadow n0 G)) (F.turn (σ (shadow n0 G)) G (shadow n0 G)) s.2 (shadow n0 G)

/-- Follow `σ` from episode `n0` on, as long as its charges, with `e` on top, stay below `c`. -/
noncomputable def Follows.replay (n0 : ℕ) (c : ℝ≥0∞) : Campaign I O := fun G =>
  if e + charged u (F.shadow σ n0 G) + u (σ (F.shadow σ n0 G)) (F.shadow σ n0 G) < c then some (F.turn (σ (F.shadow σ n0 G)) G (F.shadow σ n0 G)).1 else none

/-- Law of `a` plus the charges of `σ` over `m` episodes after `S`, in world `θ`. -/
noncomputable def bills (X : Process Θ I O) (u : I → List (I × O) → ℝ≥0∞) : ℕ → List (I × O) → ℝ≥0∞ → Θ → Measure ℝ≥0∞
  | 0, _, a, _ => Measure.dirac a
  | m + 1, S, a, θ => Measure.sum fun o => X.p (σ S) S θ o • bills X u m ((σ S, o) :: S) (a + u (σ S) S) θ

/-- Expected charges of `σ` over `n` episodes after `S`, times the chance of `S`. -/
noncomputable def bill (X : Process Θ I O) (μ : Measure Θ) (u : I → List (I × O) → ℝ≥0∞) : ℕ → List (I × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, S => u (σ S) S * X.mass μ S + ∑' o, bill X μ u n ((σ S, o) :: S)

variable {F σ}

lemma bills_int (φ : ℝ≥0∞ → ℝ≥0∞) (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞) (θ : Θ) :
    ∫⁻ x, φ x ∂bills σ X u (m + 1) S a θ = ∑' o, X.p (σ S) S θ o * ∫⁻ x, φ x ∂bills σ X u m ((σ S, o) :: S) (a + u (σ S) S) θ := by
  rw [bills, lintegral_sum_measure]; exact tsum_congr fun o => lintegral_smul_measure _ _

lemma bills_set {s : Set ℝ≥0∞} (hs : MeasurableSet s) (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞) (θ : Θ) :
    bills σ X u (m + 1) S a θ s = ∑' o, X.p (σ S) S θ o * bills σ X u m ((σ S, o) :: S) (a + u (σ S) S) θ s := by
  rw [bills, Measure.sum_apply _ hs]; rfl

lemma bills_univ : ∀ (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞) (θ : Θ), bills σ X u m S a θ Set.univ = 1
  | 0, _, _, _ => by simp [bills]
  | m + 1, S, a, θ => by rw [bills_set .univ]; simp only [bills_univ m, mul_one, X.p_one]

instance (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞) (θ : Θ) : IsProbabilityMeasure (bills σ X u m S a θ) := ⟨bills_univ m S a θ⟩

lemma bills_low {c : ℝ≥0∞} : ∀ (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞) (θ : Θ), c ≤ a → bills σ X u m S a θ {x | x < c} = 0
  | 0, _, a, _, h => by rw [bills, Measure.dirac_apply' a (show MeasurableSet {x : ℝ≥0∞ | x < c} from measurableSet_Iio)]; simp [h]
  | m + 1, S, a, θ, h => by
    rw [bills_set (show MeasurableSet {x : ℝ≥0∞ | x < c} from measurableSet_Iio)]
    exact tsum_eq_zero_iff.2 fun o => by rw [bills_low m _ _ θ (h.trans le_self_add), mul_zero]

variable [Countable O]

lemma bills_meas {φ : ℝ≥0∞ → ℝ≥0∞} : ∀ (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞), Measurable fun θ => ∫⁻ x, φ x ∂bills σ X u m S a θ
  | 0, _, a => by simp only [bills, lintegral_dirac]; exact measurable_const
  | m + 1, S, a => by
    simp only [bills_int]
    exact Measurable.tsum fun o => (X.p_meas _ _ _).mul (bills_meas m _ _)

lemma bills_mean : ∀ (m : ℕ) (S : List (I × O)) (a : ℝ≥0∞),
    ∫⁻ θ, X.like S θ * ∫⁻ x, x ∂bills σ X u m S a θ ∂μ = a * X.mass μ S + bill σ X μ u m S
  | 0, S, a => by
    simp only [bills, bill, lintegral_dirac, add_zero]
    rw [lintegral_mul_const _ (like_meas S), mul_comm]; rfl
  | m + 1, S, a => by
    have h1 : ∀ θ, X.like S θ * ∫⁻ x, x ∂bills σ X u (m + 1) S a θ = ∑' o, X.like ((σ S, o) :: S) θ * ∫⁻ x, x ∂bills σ X u m ((σ S, o) :: S) (a + u (σ S) S) θ := by
      intro θ; rw [bills_int, ← ENNReal.tsum_mul_left]; exact tsum_congr fun o => by rw [like, mul_assoc]
    simp only [h1]
    rw [lintegral_tsum (f := fun o θ => X.like ((σ S, o) :: S) θ * ∫⁻ x, x ∂bills σ X u m ((σ S, o) :: S) (a + u (σ S) S) θ)
      fun o => ((like_meas _).mul (bills_meas m _ _)).aemeasurable, tsum_congr fun o => bills_mean m ((σ S, o) :: S) _,
      CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, mass_split, bill]
    ring

omit [Countable O] in
lemma never_mass {G : List (I × O)} (h : ¬ ∃ θ, X.like G θ ≠ 0) : X.mass μ G = 0 := by
  push Not at h; simp [mass, h]

omit [Countable O] in
lemma never_next {G : List (I × O)} (h : ¬ ∃ θ, X.like G θ ≠ 0) (s : I × O) : ¬ ∃ θ, X.like (s :: G) θ ≠ 0 := by
  push Not at h ⊢; intro θ; rw [like, h, zero_mul]

omit [Countable O] in
lemma never_cost (π : Campaign I O) : ∀ (n : ℕ) (G : List (I × O)), (¬ ∃ θ, X.like G θ ≠ 0) → X.cost μ π n G = 0
  | 0, _, _ => rfl
  | n + 1, G, h => by
    rw [cost]; split
    · rfl
    · have h2 := h
      push Not at h2
      rw [tsum_eq_zero_iff.2 fun o => never_cost π n _ (never_next h _)]; simp [toll, h2]

lemma shadow_next {n0 : ℕ} {G : List (I × O)} (hG : n0 ≤ G.length) (s : I × O) :
    F.shadow σ n0 (s :: G) = heard (σ (F.shadow σ n0 G)) (F.turn (σ (F.shadow σ n0 G)) G (F.shadow σ n0 G)) s.2 (F.shadow σ n0 G) := by
  rw [Follows.shadow, ite_eq_right (by omega)]

omit [Countable O] in
lemma shadow_start {G : List (I × O)} : F.shadow σ G.length G = [] := by
  cases G with
  | nil => rfl
  | cons s G => rw [Follows.shadow, ite_eq_left (by simp)]

variable [IsFiniteMeasure μ] {n0 : ℕ} {c : ℝ≥0∞}

lemma replay_cost : ∀ (n : ℕ) (G : List (I × O)), n0 ≤ G.length → ((∃ θ, X.like G θ ≠ 0) → F.good G (F.shadow σ n0 G)) →
    X.cost μ (F.replay σ n0 c) n G ≤ (c - (e + charged u (F.shadow σ n0 G)) + F.bank G (F.shadow σ n0 G)) * X.mass μ G
  | 0, _, _, _ => zero_le
  | n + 1, G, hG, hR => by
    by_cases hv : ∃ θ, X.like G θ ≠ 0
    swap
    · rw [never_cost _ _ _ hv]; exact zero_le
    have hR := hR hv
    set S := F.shadow σ n0 G with hS
    rw [cost, Follows.replay, ← hS]
    split_ifs with hc
    swap
    · exact zero_le
    dsimp only
    set t := F.turn (σ S) G S with ht
    have hsh : ∀ o, F.shadow σ n0 ((t.1, o) :: G) = heard (σ S) t o S := fun o => by rw [shadow_next hG]
    have ih : ∀ o, X.cost μ (F.replay σ n0 c) n ((t.1, o) :: G) ≤
        (c - (e + charged u (heard (σ S) t o S)) + F.bank ((t.1, o) :: G) (heard (σ S) t o S)) * X.mass μ ((t.1, o) :: G) := by
      intro o
      have := replay_cost n ((t.1, o) :: G) (by simp; omega) (fun h => by rw [hsh]; exact F.keep _ _ _ _ hR h)
      rwa [hsh] at this
    have hch : ∀ o, c - (e + charged u (heard (σ S) t o S)) = c - (e + charged u S + if t.2 = none then 0 else u (σ S) S) := by
      intro o; rw [heard]; cases t.2 with
      | none => simp
      | some f => simp [charged, add_assoc]
    calc _ ≤ X.toll μ t.1 G + ∑' o, (c - (e + charged u S + if t.2 = none then 0 else u (σ S) S) + F.bank ((t.1, o) :: G) (heard (σ S) t o S)) * X.mass μ ((t.1, o) :: G) :=
          add_le_add le_rfl (tsum_le_tsum fun o => by rw [← hch o]; exact ih o)
      _ = (X.toll μ t.1 G + ∑' o, F.bank ((t.1, o) :: G) (heard (σ S) t o S) * X.mass μ ((t.1, o) :: G)) +
          (c - (e + charged u S + if t.2 = none then 0 else u (σ S) S)) * X.mass μ G := by
          simp only [add_mul]
          rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, mass_split]; ring
      _ ≤ (F.bank G S + if t.2 = none then 0 else u (σ S) S) * X.mass μ G + (c - (e + charged u S + if t.2 = none then 0 else u (σ S) S)) * X.mass μ G :=
          add_le_add (F.pay _ _ _ hR) le_rfl
      _ = (c - (e + charged u S + if t.2 = none then 0 else u (σ S) S) + (if t.2 = none then 0 else u (σ S) S) + F.bank G S) * X.mass μ G := by ring
      _ ≤ _ := by
          gcongr
          rw [← tsub_tsub]
          refine (tsub_add_cancel_of_le (ENNReal.le_sub_of_add_le_left ?_ ?_)).le
          · exact (le_self_add.trans_lt hc).ne_top
          · refine le_trans ?_ hc.le
            gcongr; split_ifs; exacts [zero_le, le_rfl]

lemma replay_lasts : ∀ (n m : ℕ) (G : List (I × O)), n ≤ m → n0 ≤ G.length → ((∃ θ, X.like G θ ≠ 0) → F.good G (F.shadow σ n0 G)) →
    ∫⁻ θ, X.like G θ * bills σ X u m (F.shadow σ n0 G) (e + charged u (F.shadow σ n0 G)) θ {x | x < c} ∂μ ≤ X.lasts μ (F.replay σ n0 c) n G
  | 0, m, G, _, _, _ => by
    rw [lasts, mass]
    exact lintegral_mono fun θ => (mul_le_mul_right prob_le_one _).trans (mul_one _).le
  | n + 1, m, G, hm, hG, hR => by
    by_cases hv : ∃ θ, X.like G θ ≠ 0
    swap
    · push Not at hv; simp [hv]
    have hR := hR hv
    obtain ⟨m, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by omega⟩
    set S := F.shadow σ n0 G with hS
    rw [lasts, Follows.replay, ← hS]
    have hset : MeasurableSet {x : ℝ≥0∞ | x < c} := measurableSet_Iio
    split_ifs with hc
    swap
    · refine le_of_eq (lintegral_eq_zero_of_ae_eq_zero (.of_forall fun θ => ?_))
      dsimp only [Pi.zero_apply]
      rw [bills_set hset, tsum_eq_zero_iff.2 fun o => by rw [bills_low m _ _ θ (not_lt.1 hc), mul_zero], mul_zero]
    dsimp only
    set t := F.turn (σ S) G S with ht
    have hsh : ∀ o, F.shadow σ n0 ((t.1, o) :: G) = heard (σ S) t o S := fun o => by rw [shadow_next hG]
    have ih : ∀ k, n ≤ k → ∀ o, ∫⁻ θ, X.like ((t.1, o) :: G) θ * bills σ X u k (heard (σ S) t o S) (e + charged u (heard (σ S) t o S)) θ {x | x < c} ∂μ ≤
        X.lasts μ (F.replay σ n0 c) n ((t.1, o) :: G) := by
      intro k hk o
      have := replay_lasts n k ((t.1, o) :: G) hk (by simp; omega) (fun h => by rw [hsh]; exact F.keep _ _ _ _ hR h)
      rwa [hsh] at this
    have hmeas : ∀ k S a, Measurable fun θ => bills σ X u k S a θ {x | x < c} := fun k S a => by
      simpa [lintegral_indicator_one hset] using bills_meas (X := X) (σ := σ) (u := u) (φ := {x : ℝ≥0∞ | x < c}.indicator 1) k S a
    rcases ht2 : t.2 with _ | f
    · have hh : ∀ o, heard (σ S) t o S = S := fun o => by rw [heard, ht2]
      refine le_trans ?_ (tsum_le_tsum (ih (m + 1) (by omega)))
      simp only [hh]
      rw [split t.1 G (hmeas _ _ _)]
    · have hh : ∀ o, heard (σ S) t o S = (σ S, f o) :: S := fun o => by rw [heard, ht2]
      refine le_trans (le_of_eq ?_) (tsum_le_tsum (ih m (by omega)))
      simp only [hh, charged]
      rw [← lintegral_tsum (f := fun o θ => X.like ((t.1, o) :: G) θ * bills σ X u m ((σ S, f o) :: S) (e + (charged u S + u (σ S) S)) θ {x | x < c})
        fun o => ((like_meas _).mul (hmeas _ _ _)).aemeasurable]
      refine lintegral_congr fun θ => ?_
      by_cases h0 : X.like G θ = 0
      · simp [like, h0]
      simp only [like, mul_assoc]
      rw [ENNReal.tsum_mul_left, bills_set hset]
      congr 1
      have h1 := F.same (σ S) G S f hR ht2 θ h0
      simp only [← h1, ← ENNReal.tsum_mul_right]
      rw [_root_.tsum_comm]
      refine tsum_congr fun o' => ?_
      rw [tsum_eq_single (f o') fun o ho => by rw [ite_eq_right (Ne.symm ho), zero_mul], ite_eq_left rfl, add_assoc]

/-- If another agent can be followed, one can start over: the losses are then its charges, with `e` on top. -/
theorem starts_over {N : ℕ} {Lib : Set (Campaign I O)} (F : X.Follows μ u e) (σ : List (I × O) → I) (hLib : ∀ n0 c, F.replay σ n0 c ∈ Lib) :
    X.StartsOver μ N Lib (bills σ X u N [] e) := by
  intro H hH c
  have h0 : F.shadow σ H.length H = [] := shadow_start
  refine ⟨F.replay σ H.length c, hLib _ _, ?_, ?_⟩
  · by_cases hv : ∃ θ, X.like H θ ≠ 0
    swap
    · rw [never_cost _ _ _ hv]; exact zero_le
    by_cases hc : e < c
    · refine (replay_cost (N - H.length) H le_rfl fun h => by rw [h0]; exact (F.start H h).1).trans ?_
      rw [h0, charged, add_zero]
      gcongr
      exact (add_le_add le_rfl (F.start H hv).2).trans (tsub_add_cancel_of_le hc.le).le
    · obtain ⟨n, hn⟩ : ∃ n, N - H.length = n + 1 := ⟨N - H.length - 1, by omega⟩
      rw [hn, cost, Follows.replay, ite_eq_right]
      · exact zero_le
      · rw [h0]; exact fun h => hc ((le_self_add.trans le_self_add).trans_lt h)
  · simpa [h0, charged] using replay_lasts (F := F) (σ := σ) (μ := μ) (n0 := H.length) (c := c) (N - H.length) N H (by omega) le_rfl fun h => by rw [h0]; exact (F.start H h).1

/-- Any process, any prior. If every agent can be followed from every history, the agent that runs campaigns of least price loses at most `4 ρ` times (what any agent is charged, and `e` once). -/
theorem follow_ratio {N : ℕ} {Lib : Set (Campaign I O)} {ρ : ℝ≥0∞} {P : List (I × O) → Campaign I O} (F : X.Follows μ u e) {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i H θ, X.g i H θ ≤ B)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (σ : List (I × O) → I) (hLib : ∀ n0 c, F.replay σ n0 c ∈ Lib) (hP : X.Greedy μ N Lib ρ P) (i0 : I) :
    X.play μ (runs i0 P) N [] ≤ 4 * ρ * (bill σ X μ u N [] + e * μ Set.univ) := by
  refine (linked_ratio (fun φ _ => bills_meas N [] e) hBt hB hρ hρt (starts_over F σ hLib) hP i0).trans (le_of_eq ?_)
  have h := bills_mean (μ := μ) (X := X) (σ := σ) (u := u) N [] e
  simp only [like, one_mul, mass_nil] at h
  rw [h, add_comm]

/-- Charges that are at most `l` times the mean loss, and `d`. -/
lemma bill_le {l d : ℝ≥0∞} (h : ∀ i S, u i S * X.mass μ S ≤ l * X.toll μ i S + d * X.mass μ S) : ∀ (n : ℕ) (S : List (I × O)),
    bill σ X μ u n S ≤ l * X.play μ σ n S + n * d * X.mass μ S
  | 0, _ => zero_le
  | n + 1, S => by
    calc _ ≤ l * X.toll μ (σ S) S + d * X.mass μ S + ∑' o, (l * X.play μ σ n ((σ S, o) :: S) + n * d * X.mass μ ((σ S, o) :: S)) :=
          add_le_add (h _ _) (tsum_le_tsum fun o => bill_le h n _)
      _ = _ := by
          rw [CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, ENNReal.tsum_mul_left, mass_split, play]; push_cast; ring

end Process

/-! ### A learner with a state -/

/-- One learner for all skills. Its state `x`, such as the weights of a network, is moved by every practice. What a practice shows depends on the state and on the world, and so may what it loses,
as far as that is known from the state (`c` is the mean). -/
structure Learner (Θ I O W : Type*) [MeasurableSpace Θ] where
  x0 : W
  move : I → O → W → W
  q : I → W → Θ → O → ℝ≥0∞
  c : I → W → ℝ≥0∞
  q_meas : ∀ i x o, Measurable fun θ => q i x θ o
  q_one : ∀ i x θ, ∑' o, q i x θ o = 1

namespace Learner
variable {Θ I O W : Type*} [MeasurableSpace Θ] (L : Learner Θ I O W)

/-- The state after `H`. -/
def state : List (I × O) → W
  | [] => L.x0
  | s :: H => L.move s.1 s.2 (state H)

/-- As a process on histories. -/
noncomputable def proc : Process Θ I O where
  p i H θ o := L.q i (L.state H) θ o
  g i H _ := L.c i (L.state H)
  p_meas i _ o := L.q_meas i _ o
  g_meas _ _ := measurable_const
  p_one i _ θ := L.q_one i _ θ

/-- Some world can show `H`. -/
def can (H : List (I × O)) : Prop := ∃ θ, L.proc.like H θ ≠ 0

/-- After `G`, practice `a` with its outcomes read through `f` shows what practice `i` shows in state `w`. -/
def Shows (G : List (I × O)) (a : I) (f : O → O) (i : I) (w : W) : Prop :=
  ∀ θ, L.proc.like G θ ≠ 0 → ∀ o, (∑' o', if f o' = o then L.q a (L.state G) θ o' else 0) = L.q i w θ o

variable {L} {μ : Measure Θ} [IsFiniteMeasure μ] [Countable O] {N : ℕ} {ρ : ℝ≥0∞} {P : List (I × O) → Campaign I O}

lemma toll_state (i : I) (H : List (I × O)) : L.proc.toll μ i H = L.c i (L.state H) * L.proc.mass μ H := by
  rw [Process.toll, Process.mass, ← lintegral_const_mul _ (Process.like_meas H)]
  exact lintegral_congr fun θ => mul_comm _ _

/-- **Catching up.** `good G w`: after `G` the learner is at least as well placed as in state `w`. If from every history one practice brings it to where any first practice would have brought
the fresh learner, for `e` on top of `l` times the loss and `d`, and if from then on it stays as well placed as any other agent, at `l` times its loss and `d` per episode, the agent
that runs campaigns of least price loses at most `4 ρ (l (loss of any agent) + N d + e)`. -/
theorem catch_up (good : List (I × O) → W → Prop) {l d e B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i x, L.c i x ≤ B)
    (enter : ∀ G, L.can G → ∀ i, ∃ a f, L.c a (L.state G) ≤ l * L.c i L.x0 + d + e ∧ L.Shows G a f i L.x0 ∧ ∀ o, L.can ((a, o) :: G) → good ((a, o) :: G) (L.move i (f o) L.x0))
    (step : ∀ G w, L.can G → good G w → ∀ i, ∃ a f, L.c a (L.state G) ≤ l * L.c i w + d ∧ L.Shows G a f i w ∧ ∀ o, L.can ((a, o) :: G) → good ((a, o) :: G) (L.move i (f o) w))
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hP : L.proc.Greedy μ N Set.univ ρ P) (i0 : I) (σ : List (I × O) → I) :
    L.proc.play μ (runs i0 P) N [] ≤ 4 * ρ * (l * L.proc.play μ σ N [] + (N * d + e) * μ Set.univ) := by
  have key : ∀ (i : I) (G S : List (I × O)), ∃ t : I × (O → O), (L.can G ∧ (S = [] ∨ good G (L.state S))) →
      L.c t.1 (L.state G) ≤ l * L.c i (L.state S) + d + (if S = [] then e else 0) ∧ L.Shows G t.1 t.2 i (L.state S) ∧
        ∀ o, L.can ((t.1, o) :: G) → good ((t.1, o) :: G) (L.move i (t.2 o) (L.state S)) := by
    intro i G S
    by_cases h : L.can G ∧ (S = [] ∨ good G (L.state S))
    swap
    · exact ⟨(i, id), fun h' => absurd h' h⟩
    by_cases hS : S = []
    · subst hS
      obtain ⟨a, f, h1⟩ := enter G h.1 i
      exact ⟨(a, f), fun _ => by simpa [state] using h1⟩
    · obtain ⟨a, f, h1⟩ := step G _ h.1 (h.2.resolve_left hS) i
      exact ⟨(a, f), fun _ => by simpa [hS] using h1⟩
  choose turn hturn using key
  let F : L.proc.Follows μ (fun i S => l * L.c i (L.state S) + d) e :=
    { good := fun G S => L.can G ∧ (S = [] ∨ good G (L.state S))
      turn := fun i G S => ((turn i G S).1, some (turn i G S).2)
      bank := fun _ S => if S = [] then e else 0
      start := fun G h => ⟨⟨h, Or.inl rfl⟩, by simp⟩
      keep := fun i G S o h h1 => ⟨h1, Or.inr ((hturn i G S h).2.2 o h1)⟩
      pay := fun i G S h => by
        simp only [Process.heard, reduceCtorEq, ite_false, zero_mul, tsum_zero, add_zero, toll_state]
        exact mul_le_mul_left ((hturn i G S h).1.trans (add_comm _ _).le) _
      same := fun i G S f h h1 θ hθ o => by
        have h2 : (turn i G S).2 = f := by simpa using h1
        rw [← h2]; exact (hturn i G S h).2.1 θ hθ o }
  refine (Process.follow_ratio F hBt (fun i H _ => hB i _) hρ hρt σ (fun _ _ => Set.mem_univ _) hP i0).trans ?_
  have h := Process.bill_le (X := L.proc) (μ := μ) (σ := σ) (u := fun i S => l * L.c i (L.state S) + d) (l := l) (d := d) (fun i S => by rw [toll_state]; exact (by ring : _ = _).le) N []
  rw [Process.mass_nil] at h
  calc _ ≤ 4 * ρ * (l * L.proc.play μ σ N [] + N * d * μ Set.univ + e * μ Set.univ) := by gcongr
    _ = _ := by ring

omit [Countable O] in
lemma shows_id {G : List (I × O)} {a i : I} {w : W} (h : ∀ θ o, L.q a (L.state G) θ o = L.q i w θ o) : L.Shows G a id i w := by
  intro θ _ o
  refine (tsum_eq_single o fun o' ho => ite_eq_right ho).trans ?_
  exact (ite_eq_left rfl).trans (h θ o)

/-- **A learner that can go back to its start.** For every practice `i` there is one, `again i`, that puts the first weights back and then practises `i`, for a fee of at most `e`. How the skills act on
each other through the weights is not restricted in any way. The agent that runs campaigns of least price loses at most `4 ρ` times what any agent loses, and `4 ρ e` once. -/
theorem restart (again : I → I) {e B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i x, L.c i x ≤ B) (hq : ∀ i x θ o, L.q (again i) x θ o = L.q i L.x0 θ o) (hm : ∀ i o x, L.move (again i) o x = L.move i o L.x0)
    (hc : ∀ i x, L.c (again i) x ≤ L.c i L.x0 + e) (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hP : L.proc.Greedy μ N Set.univ ρ P) (i0 : I) (σ : List (I × O) → I) :
    L.proc.play μ (runs i0 P) N [] ≤ 4 * ρ * (L.proc.play μ σ N [] + e * μ Set.univ) := by
  have h := catch_up (L := L) (μ := μ) (l := 1) (d := 0) (e := e) (fun G w => L.state G = w) hBt hB
    (fun G _ i => ⟨again i, id, by simpa using hc i _, shows_id fun θ o => hq _ _ _ _, fun o _ => by simp [state, hm]⟩)
    (fun G w _ hw i => ⟨i, id, by simp [hw], shows_id fun θ o => by rw [hw], fun o _ => by simp [state, hw]⟩) hρ hρt hP i0 σ
  simpa using h

/-- Any learner at all, with a button that puts the first weights back before a practice, for a fee `e`. -/
noncomputable def withReset (L : Learner Θ I O W) (e : ℝ≥0∞) : Learner Θ (Bool × I) O W where
  x0 := L.x0
  move i o x := L.move i.2 o (if i.1 then L.x0 else x)
  q i x := L.q i.2 (if i.1 then L.x0 else x)
  c i x := L.c i.2 (if i.1 then L.x0 else x) + if i.1 then e else 0
  q_meas i _ o := L.q_meas i.2 _ o
  q_one i _ θ := L.q_one i.2 _ θ

theorem reset_button (L : Learner Θ I O W) {e B : ℝ≥0∞} (he : e ≠ ⊤) (hBt : B ≠ ⊤) (hB : ∀ i x, L.c i x ≤ B) {P : List ((Bool × I) × O) → Campaign (Bool × I) O} (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤)
    (hP : (L.withReset e).proc.Greedy μ N Set.univ ρ P) (i0 : Bool × I) (σ : List ((Bool × I) × O) → Bool × I) :
    (L.withReset e).proc.play μ (runs i0 P) N [] ≤ 4 * ρ * ((L.withReset e).proc.play μ σ N [] + e * μ Set.univ) :=
  restart (fun i => (true, i.2)) (ENNReal.add_ne_top.2 ⟨hBt, he⟩) (fun i x => add_le_add (hB _ _) (by split_ifs; exacts [le_rfl, zero_le]))
    (fun i x θ o => by simp [withReset]) (fun i o x => by simp [withReset]) (fun i x => by simp only [withReset, ite_true]; split_ifs <;> [exact le_self_add; simp]) hρ hρt hP i0 σ

/-- **Practice never sets the learner back.** States are ordered, practice only raises them, a higher state stays higher under the same practice, and what a practice shows in the lower of two
states can be read off from what it shows in the higher. A higher state loses at most `l` times as much, and `d`. -/
theorem never_back [Preorder W] {l d B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i x, L.c i x ≤ B) (up : ∀ i o x, x ≤ L.move i o x) (hc : ∀ i w x, w ≤ x → L.c i x ≤ l * L.c i w + d)
    (hsee : ∀ i w x, w ≤ x → ∃ f : O → O, (∀ θ o, (∑' o', if f o' = o then L.q i x θ o' else 0) = L.q i w θ o) ∧ ∀ o, L.move i (f o) w ≤ L.move i o x)
    (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hP : L.proc.Greedy μ N Set.univ ρ P) (i0 : I) (σ : List (I × O) → I) :
    L.proc.play μ (runs i0 P) N [] ≤ 4 * ρ * (l * L.proc.play μ σ N [] + N * d * μ Set.univ) := by
  have h0 : ∀ G : List (I × O), L.x0 ≤ L.state G := fun G => by
    induction G with
    | nil => exact le_rfl
    | cons s G ih => exact ih.trans (up _ _ _)
  have hstep : ∀ (G : List (I × O)) w, w ≤ L.state G → ∀ i, ∃ a f, L.c a (L.state G) ≤ l * L.c i w + d ∧ L.Shows G a f i w ∧
      ∀ o, L.can ((a, o) :: G) → L.move i (f o) w ≤ L.state ((a, o) :: G) := fun G w hw i => by
    obtain ⟨f, h1, h2⟩ := hsee i w _ hw
    exact ⟨i, f, hc _ _ _ hw, fun θ _ o => h1 θ o, fun o _ => h2 o⟩
  have h := catch_up (L := L) (μ := μ) (l := l) (d := d) (e := 0) (fun G w => w ≤ L.state G) hBt hB
    (fun G _ i => by simpa using hstep G L.x0 (h0 G) i) (fun G w _ hw i => hstep G w hw i) hρ hρt hP i0 σ
  simpa using h

/-! #### An instance: skills that lift each other -/

/-- Skill `i` can be used once `M i` units of practice went into it; a practice of `i` puts `s i j` units into every skill `j`. In world `θ` skill `i` is worth having or not (`good i θ`). That shows
in a practice of `i` once it can be used. A practice loses `b i`, or 0 if the skill can be used and is known to be good. State: units, and what was seen. -/
noncomputable def lifting (good : I → Θ → Bool) (hg : ∀ i, Measurable (good i)) (M : I → ℕ) (s : I → I → ℕ) (b : I → ℝ≥0∞) : Learner Θ I (Option Bool) ((I → ℕ) × (I → Option Bool)) where
  x0 := (0, fun _ => none)
  move i o x := (x.1 + s i, if o = none then x.2 else Function.update x.2 i o)
  q i x θ o := if o = (if M i ≤ x.1 i then some (good i θ) else none) then 1 else 0
  c i x := if M i ≤ x.1 i ∧ x.2 i = some true then 0 else b i
  q_meas i x o := by
    refine Measurable.ite ?_ measurable_const measurable_const
    by_cases h : M i ≤ x.1 i
    · simp only [h, ite_true]; exact (hg i) (Set.to_countable {a | o = some a}).measurableSet
    · simp only [h, ite_false]; exact MeasurableSet.const _
  q_one i x θ := by simp

/-- For skills that lift each other, any prior, any number of skills: factor 4, though what a practice shows depends on what else was practised. -/
theorem lifting_four {good : I → Θ → Bool} (hg : ∀ i, Measurable (good i)) (M : I → ℕ) (s : I → I → ℕ) {b : I → ℝ≥0∞} {B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i, b i ≤ B)
    {P : List (I × Option Bool) → Campaign I (Option Bool)} (hP : (lifting good hg M s b).proc.Greedy μ N Set.univ 1 P) (i0 : I) (σ : List (I × Option Bool) → I) :
    (lifting good hg M s b).proc.play μ (runs i0 P) N [] ≤ 4 * (lifting good hg M s b).proc.play μ σ N [] := by
  set L := lifting good hg M s b with hL
  have hlike : ∀ (e : I × Option Bool) G θ, L.proc.like (e :: G) θ ≠ 0 → L.proc.like G θ ≠ 0 ∧ e.2 = if M e.1 ≤ (L.state G).1 e.1 then some (good e.1 θ) else none := by
    intro e G θ h
    rw [Process.like] at h
    refine ⟨left_ne_zero_of_mul h, ?_⟩
    have h2 := right_ne_zero_of_mul h
    change (if e.2 = _ then (1 : ℝ≥0∞) else 0) ≠ 0 at h2
    by_contra h3; exact h2 (ite_eq_right h3)
  have hseen : ∀ G θ, L.proc.like G θ ≠ 0 → ∀ i b, (L.state G).2 i = some b → b = good i θ := by
    intro G; induction G with
    | nil => intro θ _ i b h; exact absurd h (by simp [state, hL, lifting])
    | cons e G ih =>
      intro θ h i b h1
      obtain ⟨h2, h3⟩ := hlike e G θ h
      change (if e.2 = none then (L.state G).2 else Function.update (L.state G).2 e.1 e.2) i = some b at h1
      split_ifs at h1 with h4
      · exact ih θ h2 i b h1
      · by_cases h5 : i = e.1
        · subst h5; rw [Function.update_self, h3] at h1
          split_ifs at h1 with h6; simpa using h1.symm
        · rw [Function.update_of_ne h5] at h1; exact ih θ h2 i b h1
  let R : List (I × Option Bool) → (I → ℕ) × (I → Option Bool) → Prop := fun G w => w.1 ≤ (L.state G).1 ∧ ∀ i b, w.2 i = some b → (L.state G).2 i = some b
  have hstep : ∀ G w, L.can G → R G w → ∀ i, ∃ a f, L.c a (L.state G) ≤ 1 * L.c i w + 0 ∧ L.Shows G a f i w ∧ ∀ o, L.can ((a, o) :: G) → R ((a, o) :: G) (L.move i (f o) w) := by
    intro G w _ hw i
    refine ⟨i, fun o => if M i ≤ w.1 i then o else none, ?_, ?_, ?_⟩
    · rw [one_mul, add_zero]
      change (if M i ≤ (L.state G).1 i ∧ (L.state G).2 i = some true then 0 else b i) ≤ if M i ≤ w.1 i ∧ w.2 i = some true then 0 else b i
      split_ifs with h1 h2 h2
      · exact le_rfl
      · exact zero_le
      · exact absurd ⟨h2.1.trans (hw.1 i), hw.2 _ _ h2.2⟩ h1
      · exact le_rfl
    · intro θ _ o
      have hq : ∀ x o', L.q i x θ o' = if o' = (if M i ≤ x.1 i then some (good i θ) else none) then 1 else 0 := fun _ _ => rfl
      refine (tsum_eq_single (if M i ≤ (L.state G).1 i then some (good i θ) else none) fun o' h => by rw [hq, ite_eq_right h, ite_self]).trans ?_
      rw [hq, hq, ite_eq_left rfl]
      by_cases h1 : M i ≤ w.1 i
      · have h2 : M i ≤ (L.state G).1 i := h1.trans (hw.1 i)
        simp [h1, h2, eq_comm]
      · simp [h1, eq_comm]
    · rintro o ⟨θ, hθ⟩
      obtain ⟨h1, h2⟩ := hlike _ G θ hθ
      dsimp only at h2
      refine ⟨add_le_add hw.1 le_rfl, fun j b' h => ?_⟩
      change (if (if M i ≤ w.1 i then o else none) = none then w.2 else Function.update w.2 i (if M i ≤ w.1 i then o else none)) j = some b' at h
      change (if o = none then (L.state G).2 else Function.update (L.state G).2 i o) j = some b'
      by_cases h3 : M i ≤ w.1 i
      · simp only [h3, ite_true] at h
        split_ifs at h ⊢ with h4
        · exact hw.2 _ _ h
        · by_cases h5 : j = i
          · subst h5; rw [Function.update_self] at h ⊢; exact h
          · rw [Function.update_of_ne h5] at h ⊢; exact hw.2 _ _ h
      · simp only [h3, ite_false, ite_true] at h
        have h6 := hw.2 _ _ h
        split_ifs with h4
        · exact h6
        · by_cases h5 : j = i
          · subst h5; rw [Function.update_self]
            rw [hseen G θ h1 _ _ h6, h2]
            rw [h2] at h4; split_ifs at h4 ⊢ with h7
            · rfl
            · exact absurd rfl h4
          · rw [Function.update_of_ne h5]; exact h6
  have h := catch_up (L := L) (μ := μ) (l := 1) (d := 0) (e := 0) R hBt (fun i x => (show (if M i ≤ x.1 i ∧ x.2 i = some true then 0 else b i) ≤ B by split_ifs; exacts [zero_le, hB i]))
    (fun G hG i => by simpa using hstep G L.x0 hG ⟨fun _ => Nat.zero_le _, fun _ _ h => absurd h (by simp [hL, lifting])⟩ i) hstep le_rfl ENNReal.one_ne_top hP i0 σ
  simpa using h

end Learner

namespace Process
variable {Θ I O : Type*} [MeasurableSpace Θ] {X : Process Θ I O} {μ : Measure Θ}

lemma play_ge (r : List (I × O) → I) (n : ℕ) (H : List (I × O)) (o : O) : X.toll μ (r H) H + X.play μ r n ((r H, o) :: H) ≤ X.play μ r (n + 1) H := by
  rw [play]; exact add_le_add le_rfl (le_tsum (fun o => X.play μ r n ((r H, o) :: H)) o)

/-! ### Planning to the end of the life -/

/-- **No logarithm for a rule that counts the whole rest of the life.** `P H` plays, of all agents in the library, one with the least expected loss from `H` to episode `N`. The agent that asks `P` afresh in every
episode loses at most what any agent of the library loses. Any process, any prior, nothing foreseen. -/
theorem rollout {N : ℕ} {Lib : Set (List (I × O) → I)} {P : List (I × O) → List (I × O) → I} (hP : ∀ H, P H ∈ Lib)
    (best : ∀ H, H.length < N → ∀ σ ∈ Lib, X.play μ (P H) (N - H.length) H ≤ X.play μ σ (N - H.length) H) {σ : List (I × O) → I} (hσ : σ ∈ Lib) :
    X.play μ (fun H => P H H) N [] ≤ X.play μ σ N [] := by
  have key : ∀ n H, H.length + n = N → ∀ σ ∈ Lib, X.play μ (fun H => P H H) n H ≤ X.play μ σ n H := by
    intro n; induction n with
    | zero => intro H _ σ _; exact le_rfl
    | succ n ih =>
      intro H hH σ hσ
      have h1 := best H (by omega) σ hσ
      rw [show N - H.length = n + 1 by omega] at h1
      refine le_trans ?_ h1
      rw [play, play]
      exact add_le_add le_rfl (tsum_le_tsum fun o => ih _ (by simp; omega) _ (hP H))
  exact key N [] (by simp) σ hσ

/-! ### Loss above a level -/

variable [Countable O]

lemma play_shift {X' : Process Θ I O} (hp : X'.p = X.p) {φ : Θ → ℝ≥0∞} (hφ : Measurable φ) (hg : ∀ i H θ, X'.g i H θ = X.g i H θ + φ θ) (r : List (I × O) → I) :
    ∀ n H, X'.play μ r n H = X.play μ r n H + n * ∫⁻ θ, X.like H θ * φ θ ∂μ := by
  have hl : ∀ H θ, X'.like H θ = X.like H θ := by
    intro H θ; induction H with
    | nil => rfl
    | cons e H ih => rw [like, like, ih, hp]
  intro n; induction n with
  | zero => intro H; simp [play]
  | succ n ih =>
    intro H
    have h1 : X'.toll μ (r H) H = X.toll μ (r H) H + ∫⁻ θ, X.like H θ * φ θ ∂μ := by
      rw [toll, toll, ← lintegral_add_right (g := fun θ => X.like H θ * φ θ) _ ((like_meas H).mul hφ)]
      exact lintegral_congr fun θ => by rw [hl, hg, mul_add]
    rw [play, play, h1, tsum_congr fun o => ih _, CompleteLattice.summable.tsum_add CompleteLattice.summable, ENNReal.tsum_mul_left, split (r H) H hφ]
    push_cast; ring

/-- The process whose losses are counted from the level `f`. -/
noncomputable def above (X : Process Θ I O) (f : ℝ≥0∞) : Process Θ I O where
  p := X.p
  g i H θ := X.g i H θ - f
  p_meas := X.p_meas
  g_meas i H := (X.g_meas i H).sub measurable_const
  p_one := X.p_one

/-- From a bound for the loss above `f` to one for the loss above the best practice of the world, which loses `floor θ`, between `f` and `f + s`. Both sides are written with the floor added. -/
lemma floor_known [IsProbabilityMeasure μ] {e f s K : ℝ≥0∞} {N : ℕ} {floor : Θ → ℝ≥0∞} (hlow : ∀ θ, f ≤ floor θ) (hup : ∀ θ, floor θ ≤ f + s) (hfl : ∀ i H θ, floor θ ≤ X.g i H θ)
    {r σ : List (I × O) → I} (h : (X.above f).play μ r N [] ≤ K * ((X.above f).play μ σ N [] + e)) :
    X.play μ r N [] + K * (N * ∫⁻ θ, floor θ ∂μ) ≤ N * ∫⁻ θ, floor θ ∂μ + K * (X.play μ σ N [] + N * s + e) := by
  have hsh := fun r => play_shift (X := X.above f) (X' := X) (μ := μ) rfl (φ := fun _ => f) measurable_const (fun i H θ => (tsub_add_cancel_of_le ((hlow θ).trans (hfl i H θ))).symm) r N []
  simp only [like, one_mul, lintegral_const, measure_univ, mul_one] at hsh
  have h3 : f ≤ ∫⁻ θ, floor θ ∂μ := by simpa using lintegral_mono (μ := μ) hlow
  have h4 : ∫⁻ θ, floor θ ∂μ ≤ f + s := by simpa using lintegral_mono (μ := μ) hup
  rw [hsh, hsh]
  calc _ ≤ K * ((X.above f).play μ σ N [] + e) + N * f + K * (N * (f + s)) := by gcongr
    _ = N * f + K * ((X.above f).play μ σ N [] + N * f + N * s + e) := by ring
    _ ≤ _ := by gcongr

/-! ### Rules that read one practice at a time -/

/-- All that can be said after `H` about a single practice of each skill: the chance of each outcome, together with the chance of `H`, and the expected loss. -/
noncomputable def table (X : Process Θ I O) (μ : Measure Θ) (H : List (I × O)) (i : I) : (O → ℝ≥0∞) × ℝ≥0∞ := (fun o => X.mass μ ((i, o) :: H), X.toll μ i H)

/-- A rule that acts on the tables of the histories it has been through, and on nothing else of the process. -/
def Reads (r : (List (I × O) → I → (O → ℝ≥0∞) × ℝ≥0∞) → List (I × O) → I) : Prop := ∀ T T' H, (∀ G, G <:+ H → T G = T' G) → r T H = r T' H

end Process

namespace Learner
variable {Θ I O W : Type*} [MeasurableSpace Θ] {L : Learner Θ I O W} {μ : Measure Θ} [IsProbabilityMeasure μ] [Countable O] {N : ℕ} {ρ : ℝ≥0∞} {P : List (I × O) → Campaign I O}

/-- The learner whose losses are counted from the level `f`. -/
noncomputable def above (L : Learner Θ I O W) (f : ℝ≥0∞) : Learner Θ I O W := { L with c := fun i x => L.c i x - f }

/-- **Against the best practice of the world, if that is known up to `s`.** A learner that can go back to its start for a fee `e`; in world `θ` no practice at any stage loses less than `floor θ`, which lies
between `f` and `f + s`. The agent that runs campaigns of least price for the loss above `f` loses above the floor at most `4 ρ` times (what any agent loses above the floor, `N s`, and `e` once). -/
theorem restart_floor (again : I → I) {e f s B : ℝ≥0∞} (hBt : B ≠ ⊤) (hB : ∀ i x, L.c i x ≤ B) (hq : ∀ i x θ o, L.q (again i) x θ o = L.q i L.x0 θ o)
    (hm : ∀ i o x, L.move (again i) o x = L.move i o L.x0) (hc : ∀ i x, L.c (again i) x ≤ L.c i L.x0 + e) {floor : Θ → ℝ≥0∞} (hlow : ∀ θ, f ≤ floor θ) (hup : ∀ θ, floor θ ≤ f + s)
    (hfl : ∀ i x θ, floor θ ≤ L.c i x) (hρ : 1 ≤ ρ) (hρt : ρ ≠ ⊤) (hP : (L.above f).proc.Greedy μ N Set.univ ρ P) (i0 : I) (σ : List (I × O) → I) :
    L.proc.play μ (runs i0 P) N [] + 4 * ρ * (N * ∫⁻ θ, floor θ ∂μ) ≤ N * ∫⁻ θ, floor θ ∂μ + 4 * ρ * (L.proc.play μ σ N [] + N * s + e) := by
  refine Process.floor_known hlow hup (fun i H θ => hfl i _ θ) ?_
  have hst : ∀ H, (L.above f).state H = L.state H := fun H => by induction H with
    | nil => rfl
    | cons a H ih => rw [state, state, ih]; rfl
  have he : L.proc.above f = (L.above f).proc := by
    simp only [Process.above, proc, hst]; rfl
  have h := restart (L := L.above f) (μ := μ) again (e := e) hBt (fun i x => tsub_le_self.trans (hB i x)) hq hm
    (fun i x => (tsub_le_tsub_right (hc i x) f).trans add_tsub_le_tsub_add) hρ hρt hP i0 σ
  rw [he]; simpa using h

end Learner

/-! ### No bound without a way back -/
namespace Trap

/-- A learner with the states fresh, `some true` (free for ever) and `some false` (ruined, every episode loses `R`). Practice `true` loses 1 and leads to one of the two, each with chance 1/2; practice `false`
loses 3 and always leads to the free state. -/
noncomputable def trap (R : ℝ≥0∞) : Learner Bool Bool Bool (Option Bool) where
  x0 := none
  move i o x := if x = none then (if i then some o else some true) else x
  q i x θ o := if o = (if x = none ∧ i = true then θ else true) then 1 else 0
  c i x := if x = none then (if i then 1 else 3) else if x = some true then 0 else R
  q_meas _ _ _ := measurable_of_countable _
  q_one _ _ _ := (tsum_eq_single _ fun _ h => ite_eq_right h).trans (ite_eq_left rfl)

noncomputable def coin : Measure Bool := (2⁻¹ : ℝ≥0∞) • Measure.dirac true + (2⁻¹ : ℝ≥0∞) • Measure.dirac false

lemma coin_int (φ : Bool → ℝ≥0∞) : ∫⁻ θ, φ θ ∂coin = 2⁻¹ * φ true + 2⁻¹ * φ false := by simp [coin]

instance : IsProbabilityMeasure coin := ⟨by simp [coin, ENNReal.inv_two_add_inv_two]⟩

/-- **Some way back is needed.** Two episodes, the loss of every practice known beforehand. Every agent that runs campaigns of least price, over all campaigns, loses at least `1 + R / 2`, where another agent loses 3,
and `R` is as large as one likes. -/
theorem no_way_back (R : ℝ≥0∞) {P : List (Bool × Bool) → Campaign Bool Bool} (hP : (trap R).proc.Greedy coin 2 Set.univ 1 P) (i0 : Bool) :
    1 + R / 2 ≤ (trap R).proc.play coin (runs i0 P) 2 [] ∧ (trap R).proc.play coin (fun _ => false) 2 [] = 3 := by
  have hl : ∀ e H θ, (trap R).proc.like (e :: H) θ = (trap R).proc.like H θ * if e.2 = (if (trap R).state H = none ∧ e.1 = true then θ else true) then 1 else 0 := fun _ _ _ => rfl
  have h0 : (trap R).state [] = none := rfl
  have h1 : ∀ i o, (trap R).state [(i, o)] = if i then some o else some true := fun i o => by simp [Learner.state, trap]
  have hc : ∀ i x, (trap R).c i x = if x = none then (if i then 1 else 3) else if x = some true then 0 else R := fun _ _ => rfl
  have hm0 : (trap R).proc.mass coin [] = 1 := by rw [Process.mass_nil, measure_univ]
  have hm : ∀ o, (trap R).proc.mass coin [(true, o)] = 2⁻¹ := by
    intro o; rw [Process.mass, coin_int, hl, hl]; cases o <;> simp [h0, Process.like]
  have hd : (3 : ℝ≥0∞) * 2⁻¹ = 1 + 2⁻¹ := by
    rw [show (3 : ℝ≥0∞) = 2 + 1 by norm_num, add_mul, one_mul, ENNReal.mul_inv_cancel two_ne_zero ENNReal.ofNat_ne_top]
  constructor
  · let π : Campaign Bool Bool := fun H => if H = [] ∨ H = [(true, true)] then some true else none
    have p0 : π [] = some true := by simp [π]
    have p1 : π [(true, true)] = some true := by simp [π]
    have p2 : π [(true, false)] = none := by simp [π]
    have hcost : (trap R).proc.cost coin π 2 [] = 1 := by
      rw [Process.cost, p0]; dsimp only
      rw [tsum_bool, Process.cost, p2, Process.cost, p1]; dsimp only
      simp only [Process.cost, tsum_zero, Learner.toll_state, h0, h1, hc, hm0]; simp
    have hlasts : (trap R).proc.lasts coin π 2 [] = 2⁻¹ := by
      rw [Process.lasts, p0]; dsimp only
      rw [tsum_bool, Process.lasts, p2, Process.lasts, p1]; dsimp only
      simp only [Process.lasts, Process.mass_split, hm, zero_add]
    have hf : runs i0 P [] = true := by
      have hb := hP.best [] (by simp) π trivial
      simp only [List.length_nil, Nat.sub_zero, hcost, hlasts, one_mul] at hb
      by_contra h2
      have h3 : P [] [] = some false := by
        have h4 := hP.starts []
        rw [runs, inForce] at h2
        cases h5 : P [] [] with
        | none => exact absurd h5 h4
        | some b => rw [h5] at h2; cases b; exacts [rfl, absurd rfl h2]
      have h4 : 3 ≤ (trap R).proc.cost coin (P []) 2 [] := by
        rw [Process.cost, h3]; dsimp only
        refine le_trans (le_of_eq ?_) le_self_add
        simp [Learner.toll_state, h0, hc, hm0]
      have h5 := (mul_le_mul_left h4 2⁻¹).trans (hb.trans (Process.lasts_le (P []) 2 []))
      rw [hm0, hd] at h5
      exact absurd h5 (not_le.2 (ENNReal.lt_add_right ENNReal.one_ne_top (by simp)))
    refine le_trans ?_ (Process.play_ge _ 1 [] false)
    refine le_trans ?_ (add_le_add le_rfl (le_self_add.trans (Process.play_ge _ 0 _ false)))
    rw [hf]
    simp [Learner.toll_state, h0, h1, hc, hm0, hm, ENNReal.div_eq_inv_mul, mul_comm]
  · simp only [Process.play, tsum_bool, Learner.toll_state, h0, h1, hc, hm0]; simp

/-- A price that counts losses only up to a budget `c`: (expected loss, cut off at `c`) / (chance that the loss stays below `c`), least over the budgets that leave a chance. For one episode, `L` the loss. -/
noncomputable def capped (L : Bool → ℝ≥0∞) : ℝ≥0∞ := ⨅ (c) (_ : coin {θ | L θ < c} ≠ 0), (∫⁻ θ, min (L θ) c ∂coin) / coin {θ | L θ < c}

/-- **Cutting off the loss is worse than a logarithm.** One episode, two practices. One loses `R` with chance 1/2 and else nothing: its capped price is 0. The other always loses 1: its capped price is 1. So the rule of
least capped price takes the first and loses `R / 2` against 1, for any `R`. -/
theorem cap_fails {R : ℝ≥0∞} (hR : R ≠ 0) : capped (fun θ => if θ then R else 0) = 0 ∧ capped (fun _ => 1) = 1 ∧ ∫⁻ θ, (if θ then R else 0) ∂coin = R / 2 ∧ ∫⁻ _, 1 ∂coin = 1 := by
  have hset : ∀ s : Set Bool, coin s = 2⁻¹ * (if true ∈ s then 1 else 0) + 2⁻¹ * (if false ∈ s then 1 else 0) := fun s => by
    rw [← lintegral_indicator_one (Set.to_countable s).measurableSet, coin_int]; simp [Set.indicator]
  have hone : ∫⁻ _, (1 : ℝ≥0∞) ∂coin = 1 := by rw [lintegral_one, measure_univ]
  refine ⟨?_, ?_, by simp [coin_int, ENNReal.div_eq_inv_mul], hone⟩
  · refine le_antisymm (le_of_forall_gt fun e he => ?_) zero_le
    obtain ⟨c, hc0, hc⟩ := exists_between (lt_min he (pos_iff_ne_zero.2 hR))
    have hcR := (hc.trans_le (min_le_right _ _)).le
    have h1 : coin {θ | (if θ then R else 0) < c} = 2⁻¹ := by
      rw [hset]; simp [not_lt.2 hcR, hc0]
    refine (iInf₂_le c (by rw [h1]; simp)).trans_lt (lt_of_le_of_lt (le_of_eq ?_) (hc.trans_le (min_le_left _ _)))
    rw [h1, coin_int]
    simp only [ite_true, Bool.false_eq_true, ite_false, min_eq_right hcR, zero_le, min_eq_left, mul_zero, add_zero]
    rw [ENNReal.mul_div_right_comm, ENNReal.div_self (by simp) (by simp), one_mul]
  · have h1 : ∀ c : ℝ≥0∞, 1 < c → coin {_θ : Bool | (1 : ℝ≥0∞) < c} = 1 := fun c h => by
      rw [show {_θ : Bool | (1 : ℝ≥0∞) < c} = Set.univ by ext; simp [h], measure_univ]
    refine le_antisymm ((iInf₂_le 2 (by rw [h1 2 (by norm_num)]; simp)).trans (le_of_eq ?_)) (le_iInf₂ fun c hc => ?_)
    · rw [h1 2 (by norm_num), div_one]; dsimp only; rw [min_eq_left (show (1 : ℝ≥0∞) ≤ 2 by norm_num), hone]
    · have h : 1 < c := by
        by_contra h; exact hc (by rw [show {_θ : Bool | (1 : ℝ≥0∞) < c} = ∅ by ext; simp [h], measure_empty])
      rw [h1 c h, div_one]; dsimp only; rw [min_eq_left h.le, hone]

end Trap

/-! ### The logarithm, for rules that read one practice at a time -/
namespace Hidden
open Process

variable {J : ℕ}

/-- Names of tests: strings of `J` bits. -/
abbrev Name (J : ℕ) := Fin J → ZMod 2

noncomputable instance : MeasurableSpace (Name J) := ⊤
noncomputable instance : MeasurableSpace (Option (Name J)) := ⊤
instance : DiscreteMeasurableSpace (Option (Name J)) := ⟨fun _ => trivial⟩

/-- With chance 1/2 there is no trouble (`none`); otherwise trouble of one of `2 ^ J` kinds, equally likely. -/
noncomputable def odds (J : ℕ) : Measure (Option (Name J)) := (2⁻¹ : ℝ≥0∞) • Measure.dirac none + ∑ x : Name J, (2 * 2 ^ J : ℝ≥0∞)⁻¹ • Measure.dirac (some x)

/-- A test `(a, b)` finds the trouble `x` if `x · a = 1`. Only for the test named `h`, if there is one, the two versions differ: `(h, false)` finds it if `x · h = 0`. So the two tests named `h` find every trouble. -/
def finds (h : Option (Name J)) (a : Name J) (b : Bool) (x : Name J) : Prop := if h = some a ∧ b = false then x ⬝ᵥ a = 0 else x ⬝ᵥ a = 1

/-- What is seen: a test (`some`) says whether it finds the trouble. Going on (`none`) shows trouble if `tell`, else nothing. -/
noncomputable def shows (h : Option (Name J)) (tell : Bool) : Option (Name J × Bool) → Option (Name J) → Bool
  | some i, some x => decide (finds h i.1 i.2 x)
  | none, some _ => tell
  | _, none => false

/-- What an episode loses: `t0` or `t1` for a test, without and with trouble; `g0` or `g1` for going on. Once found, trouble is over and all is free. -/
noncomputable def lossOf (t0 t1 g0 g1 : ℝ≥0∞) (i : Option (Name J × Bool)) (H : List (Option (Name J × Bool) × Bool)) : Option (Name J) → ℝ≥0∞
  | none => if i = none then g0 else t0
  | some _ => if ∃ e ∈ H, e.2 = true then 0 else if i = none then g1 else t1

noncomputable def world (h : Option (Name J)) (tell : Bool) (t0 t1 g0 g1 : ℝ≥0∞) : Process (Option (Name J)) (Option (Name J × Bool)) Bool where
  p i _ θ o := if o = shows h tell i θ then 1 else 0
  g i H θ := lossOf t0 t1 g0 g1 i H θ
  p_meas _ _ _ := measurable_of_countable _
  g_meas _ _ := measurable_of_countable _
  p_one _ _ _ := (tsum_eq_single _ fun _ h => ite_eq_right h).trans (ite_eq_left rfl)

variable {h : Option (Name J)} {tell : Bool} {t0 t1 g0 g1 : ℝ≥0∞}

lemma odds_int (φ : Option (Name J) → ℝ≥0∞) : ∫⁻ θ, φ θ ∂odds J = 2⁻¹ * φ none + ∑ x : Name J, (2 * 2 ^ J : ℝ≥0∞)⁻¹ * φ (some x) := by
  simp [odds, lintegral_add_measure, lintegral_finsetSum_measure]

lemma odds_all : (∑ _x : Name J, (2 * 2 ^ J : ℝ≥0∞)⁻¹) = 2⁻¹ := by
  rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  have : (Fintype.card (Name J) : ℝ≥0∞) = 2 ^ J := by simp [ZMod.card]
  rw [this, ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), mul_left_comm, ENNReal.mul_inv_cancel (by simp) (by simp), mul_one]

instance : IsProbabilityMeasure (odds J) := ⟨by
  have := odds_int (J := J) fun _ => 1
  simp only [lintegral_one, mul_one, odds_all] at this
  rw [this, ENNReal.inv_two_add_inv_two]⟩

lemma like_cons (i : Option (Name J × Bool)) (o : Bool) (H θ) :
    (world h tell t0 t1 g0 g1).like ((i, o) :: H) θ = (world h tell t0 t1 g0 g1).like H θ * if o = shows h tell i θ then 1 else 0 := rfl

/-- `v` is orthogonal to all names tested in `H`, and nothing was found. If going on tells, `H` has none of it. -/
def Clear (tell : Bool) (v : Name J) (H : List (Option (Name J × Bool) × Bool)) : Prop := ∀ e ∈ H, e.2 = false ∧ (e.1 = none → tell = false) ∧ ∀ i, e.1 = some i → v ⬝ᵥ i.1 = 0

variable {v a : Name J} {H : List (Option (Name J × Bool) × Bool)}

/-- The hidden name plays no part in what a clear history says about the world. -/
lemma like_same (hv : v ⬝ᵥ a = 1) (hH : Clear tell v H) (θ) : (world (some a) tell t0 t1 g0 g1).like H θ = (world none tell t0 t1 g0 g1).like H θ := by
  induction H with
  | nil => rfl
  | cons e H ih =>
    obtain ⟨i, o⟩ := e
    rw [like_cons, like_cons, ih fun e he => hH e (List.mem_cons_of_mem _ he)]
    congr 2
    cases i with
    | none => cases θ <;> rfl
    | some i =>
      cases θ with
      | none => rfl
      | some x =>
        have h1 : a ≠ i.1 := fun h => by
          have := (hH _ List.mem_cons_self).2.2 i rfl
          rw [← h, hv] at this; exact absurd this (by decide)
        simp [shows, finds, h1]

/-- Trouble `x` and trouble `x + v` look the same. -/
lemma like_move (hH : Clear tell v H) (x : Name J) : (world none tell t0 t1 g0 g1).like H (some (x + v)) = (world none tell t0 t1 g0 g1).like H (some x) := by
  induction H with
  | nil => rfl
  | cons e H ih =>
    obtain ⟨i, o⟩ := e
    rw [like_cons, like_cons, ih fun e he => hH e (List.mem_cons_of_mem _ he)]
    congr 2
    cases i with
    | none => rfl
    | some i => simp [shows, finds, add_dotProduct, (hH _ List.mem_cons_self).2.2 i rfl]

/-- After a clear history the tables say nothing about the hidden name. -/
lemma table_same (hv : v ⬝ᵥ a = 1) (hH : Clear tell v H) : table (world (some a) tell t0 t1 g0 g1) (odds J) H = table (world none tell t0 t1 g0 g1) (odds J) H := by
  funext i
  refine Prod.ext (funext fun o => ?_) (lintegral_congr fun θ => by rw [like_same hv hH]; rfl)
  change ∫⁻ θ, _ ∂odds J = ∫⁻ θ, _ ∂odds J
  rw [odds_int, odds_int]
  congr 1
  · rw [like_cons, like_cons, like_same hv hH]; cases i <;> rfl
  by_cases hi : i = some (a, false)
  · subst hi
    rw [← Equiv.sum_comp (Equiv.addRight v)]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [Equiv.coe_addRight, like_cons, like_cons, like_same hv hH, like_move hH]
    congr 3
    have h2 : ∀ z : ZMod 2, (z + 1 = 0) = (z = 1) := by decide
    simp [shows, finds, add_dotProduct, hv, h2]
  · refine Finset.sum_congr rfl fun x _ => ?_
    rw [like_cons, like_cons, like_same hv hH]
    congr 3
    cases i with
    | none => rfl
    | some i =>
      have : ¬ (a = i.1 ∧ i.2 = false) := fun h => hi (by rw [h.1, ← h.2])
      simp [shows, finds, this]

/-- Fewer than `J` names leave a direction open. -/
lemma open_direction (l : List (Name J)) (hl : l.length < J) : ∃ v : Name J, v ≠ 0 ∧ ∀ a ∈ l, v ⬝ᵥ a = 0 := by
  obtain ⟨x, y, hxy, h⟩ := Fintype.exists_ne_map_eq_of_card_lt (fun (x : Name J) (k : Fin l.length) => x ⬝ᵥ l[k]) (by
    simp only [Fintype.card_fun, ZMod.card, Fintype.card_fin]; exact Nat.pow_lt_pow_right (by norm_num) hl)
  refine ⟨x - y, sub_ne_zero.2 hxy, fun a ha => ?_⟩
  obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 ha
  rw [sub_dotProduct, sub_eq_zero]; exact congrFun h ⟨k, hk⟩

/-- Names tested in `H`. -/
def tested (H : List (Option (Name J × Bool) × Bool)) : List (Name J) := H.filterMap fun e => e.1.map Prod.fst

lemma clear_of (hq : ∀ e ∈ H, e.2 = false ∧ (e.1 = none → tell = false)) (hv : ∀ b ∈ tested H, v ⬝ᵥ b = 0) : Clear tell v H := fun e he =>
  ⟨(hq e he).1, (hq e he).2, fun i hi => hv _ (List.mem_filterMap.2 ⟨e, he, by simp [hi]⟩)⟩

/-- No trouble, and trouble 0, which no test but `(h, false)` finds, are possible after every clear history. -/
lemma like_quiet (hv : v ⬝ᵥ a = 1) (hH : Clear tell v H) : (world (some a) tell t0 t1 g0 g1).like H none = 1 ∧ (world (some a) tell t0 t1 g0 g1).like H (some 0) = 1 := by
  rw [like_same hv hH, like_same hv hH]
  induction H with
  | nil => exact ⟨rfl, rfl⟩
  | cons e H ih =>
    obtain ⟨i, o⟩ := e
    obtain ⟨h1, h2⟩ := ih fun e he => hH e (List.mem_cons_of_mem _ he)
    have h3 := hH _ List.mem_cons_self
    have ho : o = false := h3.1
    subst ho
    rw [like_cons, like_cons, h1, h2]
    cases i with
    | none => simp [shows, h3.2.1 rfl]
    | some i => simp [shows, finds]

/-- The rule in the dark. `r none` is what it does if no name is special. It cannot tell the difference, so it goes on testing or bears the trouble. -/
lemma dark {r : Option (Name J) → List (Option (Name J × Bool) × Bool) → Option (Name J × Bool)}
    (hr : ∀ v a H, v ⬝ᵥ a = 1 → Clear tell v H → r (some a) H = r none H) : ∀ (n : ℕ) (H : List (Option (Name J × Bool) × Bool)),
    (∀ e ∈ H, e.2 = false ∧ (e.1 = none → tell = false)) → (tested H).length < J → ∃ v : Name J, v ≠ 0 ∧ Clear tell v H ∧ ∀ a, v ⬝ᵥ a = 1 → ∀ q : ℝ≥0∞,
      q ≤ ((J - (tested H).length : ℕ) : ℝ≥0∞) * (2⁻¹ * t0) → q ≤ ((n + 1 + (tested H).length - J : ℕ) : ℝ≥0∞) * ((2 * 2 ^ J : ℝ≥0∞)⁻¹ * g1) → (tell = true → q ≤ (2 * 2 ^ J : ℝ≥0∞)⁻¹ * g1) →
        q ≤ (world (some a) tell t0 t1 g0 g1).play (odds J) (r (some a)) n H
  | 0, H, hq, hl => by
    obtain ⟨v, h0, h1⟩ := open_direction _ hl
    refine ⟨v, h0, clear_of hq h1, fun a _ q _ h3 _ => ?_⟩
    rw [show 0 + 1 + (tested H).length - J = 0 by omega, Nat.cast_zero, zero_mul] at h3
    exact h3.trans zero_le
  | n + 1, H, hq, hl => by
    have hnone : ∀ e ∈ H, ¬ e.2 = true := fun e he h => by rw [(hq e he).1] at h; exact Bool.false_ne_true h
    cases hi : r none H with
    | none =>
      have hgo : ∀ v a, v ⬝ᵥ a = 1 → Clear tell v H → (2 * 2 ^ J : ℝ≥0∞)⁻¹ * g1 ≤ (world (some a) tell t0 t1 g0 g1).toll (odds J) none H := by
        intro v a hv hH
        rw [toll, odds_int]
        refine le_trans ?_ le_add_self
        refine le_trans (le_of_eq ?_) (Finset.single_le_sum (f := fun x => (2 * 2 ^ J : ℝ≥0∞)⁻¹ * ((world (some a) tell t0 t1 g0 g1).like H (some x) * (world (some a) tell t0 t1 g0 g1).g none H (some x)))
          (fun _ _ => zero_le) (Finset.mem_univ 0))
        rw [(like_quiet hv hH).2, one_mul]
        congr 1
        change g1 = if ∃ e ∈ H, e.2 = true then 0 else if (none : Option (Name J × Bool)) = none then g1 else t1
        rw [ite_eq_right (by simpa using hnone), ite_eq_left rfl]
      rcases Bool.eq_false_or_eq_true tell with htell | htell
      · obtain ⟨v, h0, h1⟩ := open_direction _ hl
        have hH := clear_of hq h1
        refine ⟨v, h0, hH, fun a hv q _ _ h4 => ((h4 htell).trans (hgo v a hv hH)).trans ?_⟩
        refine le_trans ?_ (le_self_add.trans (play_ge _ n H false))
        rw [hr v a H hv hH, hi]
      · obtain ⟨v, h0, hH, h2⟩ := dark hr n ((none, false) :: H) (fun e he => by rcases List.mem_cons.1 he with rfl | he; exacts [⟨rfl, fun _ => htell⟩, hq e he]) (by simpa [tested] using hl)
        have hH' : Clear tell v H := fun e he => hH e (List.mem_cons_of_mem _ he)
        refine ⟨v, h0, hH', fun a hv q h3 h4 _ => ?_⟩
        have ht : tested ((none, false) :: H) = tested H := by simp [tested]
        rw [ht] at h2
        have h5 := h2 a hv (q - (2 * 2 ^ J : ℝ≥0∞)⁻¹ * g1) (tsub_le_self.trans h3) (by
          rw [tsub_le_iff_right]
          refine h4.trans ?_
          rw [← add_one_mul]
          refine mul_le_mul_left ?_ _
          exact_mod_cast (by omega : n + 1 + 1 + (tested H).length - J ≤ n + 1 + (tested H).length - J + 1)) (fun h => absurd (h.symm.trans htell) (by simp))
        refine le_trans ?_ (play_ge _ n H false)
        rw [hr v a H hv hH', hi]
        exact le_add_tsub.trans (add_le_add (hgo v a hv hH') h5)
    | some i =>
      have hte : ∀ v a, v ⬝ᵥ a = 1 → Clear tell v H → 2⁻¹ * t0 ≤ (world (some a) tell t0 t1 g0 g1).toll (odds J) (some i) H := by
        intro v a hv hH
        rw [toll, odds_int, (like_quiet hv hH).1, one_mul]
        exact le_self_add
      have ht : tested ((some i, false) :: H) = i.1 :: tested H := by simp [tested]
      by_cases hk : (tested H).length + 1 < J
      · obtain ⟨v, h0, hH, h2⟩ := dark hr n ((some i, false) :: H) (fun e he => by rcases List.mem_cons.1 he with rfl | he; exacts [⟨rfl, fun h => by simp at h⟩, hq e he]) (by rw [ht]; simpa using hk)
        have hH' : Clear tell v H := fun e he => hH e (List.mem_cons_of_mem _ he)
        refine ⟨v, h0, hH', fun a hv q h3 h4 h6 => ?_⟩
        rw [ht, List.length_cons] at h2
        have h5 := h2 a hv (q - 2⁻¹ * t0) (by
          rw [tsub_le_iff_right, ← add_one_mul]
          refine h3.trans (mul_le_mul_left ?_ _)
          exact_mod_cast (by omega : J - (tested H).length ≤ J - ((tested H).length + 1) + 1)) (tsub_le_self.trans (h4.trans (by
          rw [show n + 1 + ((tested H).length + 1) - J = n + 1 + 1 + (tested H).length - J by omega]))) (fun h => tsub_le_self.trans (h6 h))
        refine le_trans ?_ (play_ge _ n H false)
        rw [hr v a H hv hH', hi]
        exact le_add_tsub.trans (add_le_add (hte v a hv hH') h5)
      · obtain ⟨v, h0, h1⟩ := open_direction _ hl
        have hH := clear_of hq h1
        refine ⟨v, h0, hH, fun a hv q h3 _ _ => ?_⟩
        rw [show J - (tested H).length = 1 by omega, Nat.cast_one, one_mul] at h3
        refine (h3.trans (hte v a hv hH)).trans (le_trans ?_ (le_self_add.trans (play_ge _ n H false)))
        rw [hr v a H hv hH, hi]

/-- The agent that knows the special name: both its tests, then on. -/
noncomputable def knower (a : Name J) (H : List (Option (Name J × Bool) × Bool)) : Option (Name J × Bool) := if H.length = 0 then some (a, true) else if H.length = 1 then some (a, false) else none

lemma found (a : Name J) (o o' : Bool) (H) (hH : [(some (a, false), o'), (some (a, true), o)] <:+ H) (x : Name J) (h : (world (some a) tell t0 t1 g0 g1).like H (some x) ≠ 0) : ∃ e ∈ H, e.2 = true := by
  have h0 : (world (some a) tell t0 t1 g0 g1).like [(some (a, false), o'), (some (a, true), o)] (some x) ≠ 0 := by
    obtain ⟨G, rfl⟩ := hH
    induction G with
    | nil => exact h
    | cons e G ih => exact ih (left_ne_zero_of_mul h)
  have h1 : o' = shows (some a) tell (some (a, false)) (some x) := by
    by_contra h2; exact h0 (by rw [like_cons, ite_eq_right h2, mul_zero])
  have h2 : o = shows (some a) tell (some (a, true)) (some x) := by
    by_contra h2; exact h0 (by rw [like_cons, like_cons, ite_eq_right h2, mul_zero, zero_mul])
  have h3 : ∀ z : ZMod 2, z = 0 ∨ z = 1 := by decide
  rcases h3 (x ⬝ᵥ a) with h4 | h4
  · exact ⟨_, hH.mem (by simp : (some (a, false), o') ∈ _), by rw [h1]; simp [shows, finds, h4]⟩
  · exact ⟨_, hH.mem (by simp : (some (a, true), o) ∈ _), by rw [h2]; simp [shows, finds, h4]⟩

lemma knower_le (a : Name J) (N : ℕ) : (world (some a) tell t0 t1 0 g1).play (odds J) (knower a) N [] ≤ t0 + t1 := by
  set X := world (some a) tell t0 t1 0 g1 with hX
  have hzero : ∀ n H, (∃ o o', [(some (a, false), o'), (some (a, true), o)] <:+ H) → X.play (odds J) (knower a) n H = 0 := by
    intro n; induction n with
    | zero => intro H _; rfl
    | succ n ih =>
      rintro H ⟨o, o', hH⟩
      have hl : 2 ≤ H.length := by simpa using hH.length_le
      have hk : knower a H = none := by rw [knower, ite_eq_right (by omega), ite_eq_right (by omega)]
      rw [play, hk, tsum_eq_zero_iff.2 fun o2 => ih _ ⟨o, o', hH.trans (List.suffix_cons _ _)⟩, add_zero, toll]
      refine lintegral_eq_zero_of_ae_eq_zero (.of_forall fun θ => ?_)
      cases θ with
      | none => change X.like H none * (if (none : Option (Name J × Bool)) = none then 0 else t0) = 0; simp
      | some x =>
        by_cases h0 : X.like H (some x) = 0
        · simp [h0]
        · change X.like H (some x) * (if ∃ e ∈ H, e.2 = true then 0 else _) = 0
          rw [ite_eq_left (found a o o' H hH x h0), mul_zero]
  let c : Option (Name J) → ℝ≥0∞ := fun θ => if θ = none then t0 else t1
  have hc : ∫⁻ θ, c θ ∂odds J = 2⁻¹ * (t0 + t1) := by
    rw [odds_int]; simp only [c, ite_true, reduceCtorEq, ite_false]; rw [← Finset.sum_mul, odds_all]; ring
  have hto : ∀ i H, X.toll (odds J) (some i) H ≤ ∫⁻ θ, X.like H θ * c θ ∂odds J := fun i H => lintegral_mono fun θ => by
    refine mul_le_mul_right ?_ _
    cases θ with
    | none => exact le_rfl
    | some x => change (if _ then 0 else t1) ≤ t1; split_ifs; exacts [zero_le, le_rfl]
  have h1 : ∀ n o, X.play (odds J) (knower a) n [(some (a, true), o)] ≤ ∫⁻ θ, X.like [(some (a, true), o)] θ * c θ ∂odds J := by
    intro n o; cases n with
    | zero => exact zero_le
    | succ n =>
      rw [play, show knower a [(some (a, true), o)] = some (a, false) from rfl, tsum_eq_zero_iff.2 fun o' => hzero n _ ⟨o, o', List.suffix_rfl⟩, add_zero]
      exact hto _ _
  cases N with
  | zero => exact zero_le
  | succ n =>
    rw [play, show knower a [] = some (a, true) from rfl]
    calc _ ≤ ∫⁻ θ, X.like [] θ * c θ ∂odds J + ∑' o, ∫⁻ θ, X.like [(some (a, true), o)] θ * c θ ∂odds J := add_le_add (hto _ _) (tsum_le_tsum fun o => h1 n o)
      _ = 2⁻¹ * (t0 + t1) + 2⁻¹ * (t0 + t1) := by rw [split _ [] (measurable_of_countable c)]; simp only [like, one_mul, hc]
      _ = _ := by rw [← add_mul, ENNReal.inv_two_add_inv_two, one_mul]

lemma reads_same {r : (List (Option (Name J × Bool) × Bool) → Option (Name J × Bool) → (Bool → ℝ≥0∞) × ℝ≥0∞) → List (Option (Name J × Bool) × Bool) → Option (Name J × Bool)} (hr : Reads r)
    (hv : v ⬝ᵥ a = 1) (hH : Clear tell v H) : r (table (world (some a) tell t0 t1 g0 g1) (odds J)) H = r (table (world none tell t0 t1 g0 g1) (odds J)) H :=
  hr _ _ _ fun _ hG => table_same hv fun e he => hH e (hG.mem he)

lemma name_of (hv : v ≠ 0) : ∃ a : Name J, v ⬝ᵥ a = 1 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hv
  have h3 : ∀ z : ZMod 2, z ≠ 0 → z = 1 := by decide
  exact ⟨Pi.single j 1, by rw [dotProduct_single, mul_one]; exact h3 _ hj⟩

/-- **The logarithm stays for every rule that reads one practice at a time.** Trouble has chance 1/2; whoever goes on with it loses `J 2^J` once and is then free. Tests cost 1 and two of them would find any trouble.
Take any rule that acts on the tables of single practices, however it uses them: it may cap losses, weigh them, or know the whole family but for the special name. For some name it loses at least
`J / 2`, where the agent that knows the name loses at most 2. The large loss is `J 2^J`, so `J` is about its logarithm. -/
theorem table_log {N : ℕ} (hN : J ≤ N) {r : (List (Option (Name J × Bool) × Bool) → Option (Name J × Bool) → (Bool → ℝ≥0∞) × ℝ≥0∞) → List (Option (Name J × Bool) × Bool) → Option (Name J × Bool)}
    (hr : Reads r) : ∃ a : Name J, (J : ℝ≥0∞) / 2 ≤ (world (some a) true 1 1 0 (J * 2 ^ J)).play (odds J) (r (table (world (some a) true 1 1 0 (J * 2 ^ J)) (odds J))) N [] ∧
      (world (some a) true 1 1 0 (J * 2 ^ J)).play (odds J) (knower a) N [] ≤ 2 := by
  have h2 : ∀ a : Name J, (world (some a) true 1 1 0 (J * 2 ^ J)).play (odds J) (knower a) N [] ≤ 2 := fun a => (knower_le a N).trans (by norm_num)
  rcases Nat.eq_zero_or_pos J with h0 | h0
  · subst h0; exact ⟨0, by simp, h2 0⟩
  have hs : (2 * 2 ^ J : ℝ≥0∞)⁻¹ * (J * 2 ^ J) = J / 2 := by
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), ENNReal.div_eq_inv_mul, mul_assoc, mul_left_comm _ (J : ℝ≥0∞), ENNReal.inv_mul_cancel (by simp) (by simp), mul_one]
  obtain ⟨v, hv, -, h⟩ := dark (tell := true) (t0 := 1) (t1 := 1) (g0 := 0) (g1 := J * 2 ^ J) (r := fun h => r (table (world h true 1 1 0 (J * 2 ^ J)) (odds J)))
    (fun v a H hv hH => reads_same hr hv hH) N [] (by simp) (by simpa [tested] using h0)
  obtain ⟨a, ha⟩ := name_of hv
  refine ⟨a, h a ha _ (by simp [tested, ENNReal.div_eq_inv_mul, mul_comm]) ?_ (fun _ => hs.ge), h2 a⟩
  rw [hs]
  refine le_mul_of_one_le_left zero_le ?_
  exact_mod_cast (by simp [tested]; omega : 1 ≤ N + 1 + (tested ([] : List (Option (Name J × Bool) × Bool))).length - J)

/-- What the best practice of any stage loses in each world. -/
noncomputable def least : Option (Name J) → ℝ≥0∞ := fun θ => if θ = none then 1 else 0

/-- **Against the best practice of the world the logarithm stays even if every loss is known beforehand.** A test loses 2, going on loses 1, and all is free once trouble was found. The best practice loses 1 in the
world without trouble and 0 in the others, 1/2 in the mean. For every rule that reads one practice at a time there is a name for which it loses at least `J / 2` above that in `N` episodes, where another agent loses at most 3 above it. -/
theorem floor_log {N : ℕ} (hN : J + J * 2 ^ J ≤ N) {r : (List (Option (Name J × Bool) × Bool) → Option (Name J × Bool) → (Bool → ℝ≥0∞) × ℝ≥0∞) → List (Option (Name J × Bool) × Bool) → Option (Name J × Bool)}
    (hr : Reads r) : ∃ a : Name J, let X := world (some a) false 2 2 1 1
      (∀ i H θ θ', X.like H θ ≠ 0 → X.like H θ' ≠ 0 → X.g i H θ = X.g i H θ') ∧ (∀ i H θ, least θ ≤ X.g i H θ) ∧ (∀ θ, ∃ i H, X.g i H θ = least θ) ∧
      N * ∫⁻ θ, least θ ∂odds J + J / 2 ≤ X.play (odds J) (r (table X (odds J))) N [] ∧ X.play (odds J) (knower a) N [] ≤ N * ∫⁻ θ, least θ ∂odds J + 3 := by
  have hsh : ∀ (a : Name J) (r' : List (Option (Name J × Bool) × Bool) → Option (Name J × Bool)), (world (some a) false 2 2 1 1).play (odds J) r' N [] =
      N * ∫⁻ θ, least θ ∂odds J + (world (some a) false 1 2 0 1).play (odds J) r' N [] := by
    intro a r'
    rw [play_shift (X := world (some a) false 1 2 0 1) (X' := world (some a) false 2 2 1 1) (φ := least) rfl (measurable_of_countable _) (fun i H θ => ?_) r' N [], add_comm]
    · simp [like]
    · change lossOf 2 2 1 1 i H θ = lossOf 1 2 0 1 i H θ + least θ
      cases θ with
      | none => simp only [lossOf, least, ite_true]; split_ifs <;> norm_num
      | some x => simp [lossOf, least]
  have hquiet : ∀ (a : Name J) H, (world (some a) false 2 2 1 1).like H none ≠ 0 → ¬ ∃ e ∈ H, e.2 = true := by
    intro a H; induction H with
    | nil => simp
    | cons e H ih =>
      obtain ⟨i, o⟩ := e
      intro h; rw [like_cons] at h
      rintro ⟨e, he, h1⟩
      rcases List.mem_cons.1 he with rfl | he
      · have h2 := right_ne_zero_of_mul h
        dsimp only at h1; subst h1
        exact h2 (ite_eq_right (by cases i <;> simp [shows]))
      · exact ih (left_ne_zero_of_mul h) ⟨e, he, h1⟩
  have hall : ∀ a : Name J, (∀ i H θ θ', (world (some a) false 2 2 1 1).like H θ ≠ 0 → (world (some a) false 2 2 1 1).like H θ' ≠ 0 →
      (world (some a) false 2 2 1 1).g i H θ = (world (some a) false 2 2 1 1).g i H θ') ∧ (∀ i H θ, least θ ≤ (world (some a) false 2 2 1 1).g i H θ) ∧
      (∀ θ, ∃ i H, (world (some a) false 2 2 1 1).g i H θ = least θ) ∧ (world (some a) false 2 2 1 1).play (odds J) (knower a) N [] ≤ N * ∫⁻ θ, least θ ∂odds J + 3 := by
    intro a
    refine ⟨fun i H θ θ' h1 h2 => ?_, fun i H θ => ?_, fun θ => ?_, ?_⟩
    · change lossOf 2 2 1 1 i H θ = lossOf 2 2 1 1 i H θ'
      cases θ <;> cases θ' <;> simp only [lossOf]
      · rw [ite_eq_right (hquiet a H h1)]
      · rw [ite_eq_right (hquiet a H h2)]
    · change least θ ≤ lossOf 2 2 1 1 i H θ
      cases θ with
      | none => simp only [lossOf, least, ite_true]; split_ifs <;> norm_num
      | some x => simp [least]
    · cases θ with
      | none => exact ⟨none, [], by simp [world, lossOf, least]⟩
      | some x => exact ⟨none, [(none, true)], by simp [world, lossOf, least]⟩
    · rw [hsh]; exact add_le_add le_rfl ((knower_le a N).trans (by norm_num))
  rcases Nat.eq_zero_or_pos J with h0 | h0
  · subst h0; obtain ⟨h1, h2, h3, h4⟩ := hall 0
    exact ⟨0, h1, h2, h3, by rw [hsh]; simp, h4⟩
  obtain ⟨v, hv, -, h⟩ := dark (tell := false) (t0 := 1) (t1 := 2) (g0 := 0) (g1 := 1) (r := fun h => r (table (world h false 2 2 1 1) (odds J)))
    (fun v a H hv hH => reads_same hr hv hH) N [] (by simp) (by simpa [tested] using h0)
  obtain ⟨a, ha⟩ := name_of hv
  obtain ⟨h1, h2, h3, h4⟩ := hall a
  refine ⟨a, h1, h2, h3, ?_, h4⟩
  rw [hsh]
  refine add_le_add le_rfl (h a ha _ (by simp [tested, ENNReal.div_eq_inv_mul, mul_comm]) ?_ (by simp))
  have h5 : ((J * 2 ^ J : ℕ) : ℝ≥0∞) * (2 * 2 ^ J : ℝ≥0∞)⁻¹ = J / 2 := by
    push_cast
    rw [ENNReal.mul_inv (Or.inl two_ne_zero) (Or.inl ENNReal.ofNat_ne_top), mul_mul_mul_comm, ENNReal.mul_inv_cancel (by simp) (by simp), mul_one, ENNReal.div_eq_inv_mul, mul_comm]
  rw [mul_one, ← h5]
  refine mul_le_mul_left ?_ _
  exact_mod_cast (by simp [tested]; omega : J * 2 ^ J ≤ N + 1 + (tested ([] : List (Option (Name J × Bool) × Bool))).length - J)

end Hidden

end Practice
end Bamdp

#print axioms Bamdp.Practice.Process.linked_ratio
#print axioms Bamdp.Practice.Process.greedy_finite
#print axioms Bamdp.Practice.Process.greedy_exists
#print axioms Bamdp.Practice.Process.starts_over
#print axioms Bamdp.Practice.Process.follow_ratio
#print axioms Bamdp.Practice.Learner.catch_up
#print axioms Bamdp.Practice.Learner.restart
#print axioms Bamdp.Practice.Learner.reset_button
#print axioms Bamdp.Practice.Learner.never_back
#print axioms Bamdp.Practice.Learner.lifting_four
#print axioms Bamdp.Practice.Trap.no_way_back
#print axioms Bamdp.Practice.Trap.cap_fails
#print axioms Bamdp.Practice.Process.rollout
#print axioms Bamdp.Practice.Process.play_shift
#print axioms Bamdp.Practice.Process.floor_known
#print axioms Bamdp.Practice.Learner.restart_floor
#print axioms Bamdp.Practice.Hidden.knower_le
#print axioms Bamdp.Practice.Hidden.table_log
#print axioms Bamdp.Practice.Hidden.floor_log
