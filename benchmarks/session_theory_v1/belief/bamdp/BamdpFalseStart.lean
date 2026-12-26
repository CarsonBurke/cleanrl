import BamdpOnePlan

/-!
# The weight of the truth is paid on false starts only

`BamdpOnePlan.one_plan` divides the believed loss of a plan by the weight `w` of the truth. That is the true loss of the plan, once, and `1 / w` times all it loses in the other worlds, to the end of the life, also what every policy has to lose there. Here the factor falls only on what is lost in the other worlds until they are told apart: what is lost there later cancels against the same loss of the rule.
With `K` doors and nothing to pay once the right one is known this bound is `K / 2` times smaller. If each world costs `L` in any case and `L` falls due after the test, `one_plan` has `L / w` and this one `L`. With a noisy test it can also be the larger one (`review/wholelife/false_start.py`). `BamdpRegret.regret` has the additive form for any process, without a way back: `1 / w` falls on what `σ` loses in the other worlds beyond what the rule loses there. Acts are any, plans are maps from histories to acts, and there is no list.

* `false_start`: `r` is within `ε` of best by the belief, or only no worse than one plan: "follow `σ` until a test on what is seen speaks against it, then go back to the first weights and do what `r` does". `σ` may be the best plan of the true world. Then
  true loss of `r` × (1 - `p`) ≤ true loss of `σ` + fee + (loss of the false start in the other worlds, up to the test, + `ε`) / `w`,
  with `p` the chance that the test speaks against a true world. Losses count from the best of each world.
* `Gamble.sharp`: `1 / w` on the false start cannot be avoided: equality, in the smallest process.
* `Gamble.spoilt`: without a way back the loss of the false start is no longer bounded by a test. Holding is best by the belief and loses `N a` in truth, where the best plan loses 0. (In this process nothing is ever seen; `spoilt_seen` in `BamdpRegret` is the case where the gamble shows the world.)
The test and `p` are in the proof only. The rule does not know them; they may be chosen best for the bound.

What it does not say.
* `p` bounds the test in almost every true world. For one true world and a likelihood ratio that has to reach `C`, `p ≤ 1 / C` is Ville's inequality (by hand).
* A way back is a button here, with the past remembered but without effect. Something weaker may do.
* The same with the weight that the truth has after a history, instead of `w`, is `one_plan` from that history on (by hand). In the mean over the truth one over that weight is at most `1 / w`, so it gains nothing before the evidence is in.
* The literature was not searched. `doubt_once` has the like for separate skills.
-/

open MeasureTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Process

section FalseStart
variable {Θ I O : Type*} [MeasurableSpace Θ] {X : Process Θ I O} {μ ν ρ : Measure Θ}

/-! ### Laws of the world, added and weighted -/

omit [MeasurableSpace Θ] in
lemma tsum_swap {α β : Type*} (f : α → β → ℝ≥0∞) : ∑' a, ∑' b, f a b = ∑' b, ∑' a, f a b := ENNReal.tsum_comm

lemma play_add (r : List (I × O) → I) : ∀ n H, X.play (μ + ν) r n H = X.play μ r n H + X.play ν r n H
  | 0, _ => by simp [play]
  | n + 1, H => by
    rw [play, play, play, toll, toll, toll, lintegral_add_measure, tsum_congr fun o => play_add r n _, tsum_add]; ring

lemma play_smul (c : ℝ≥0∞) (r : List (I × O) → I) : ∀ n H, X.play (c • μ) r n H = c * X.play μ r n H
  | 0, _ => by simp [play]
  | n + 1, H => by
    rw [play, play, toll, toll, lintegral_smul_measure, tsum_congr fun o => play_smul c r n _, ENNReal.tsum_mul_left, mul_add, smul_eq_mul]

lemma play_mono (h : μ ≤ ν) (r : List (I × O) → I) : ∀ n H, X.play μ r n H ≤ X.play ν r n H
  | 0, _ => le_rfl
  | n + 1, H => by
    rw [play, play]; exact add_le_add (lintegral_mono' h le_rfl) (tsum_le_tsum fun o => play_mono h r n _)

lemma play_longer (r : List (I × O) → I) : ∀ n H, X.play μ r n H ≤ X.play μ r (n + 1) H
  | 0, _ => zero_le
  | n + 1, H => by rw [play, play]; exact add_le_add le_rfl (tsum_le_tsum fun o => play_longer r n _)

lemma play_longer' (r : List (I × O) → I) {n N : ℕ} (h : n ≤ N) (H : List (I × O)) : X.play μ r n H ≤ X.play μ r N H :=
  monotone_nat_of_le_succ (fun n => play_longer (X := X) (μ := μ) r n H) h

variable [Countable O]

/-- The loss under weighted laws of the world adds up. -/
lemma play_sum {f : O → Θ → ℝ≥0∞} (hf : ∀ o, Measurable (f o)) (r : List (I × O) → I) : ∀ n G, ∑' o, X.play (μ.withDensity (f o)) r n G = X.play (μ.withDensity fun θ => ∑' o, f o θ) r n G
  | 0, _ => by simp [play]
  | n + 1, G => by
    have hs : Measurable fun θ => ∑' o, f o θ := Measurable.tsum hf
    have hm : Measurable fun θ => X.like G θ * X.g (r G) G θ := (like_meas G).mul (X.g_meas _ _)
    simp only [play]
    rw [tsum_add, tsum_swap, tsum_congr fun o => play_sum hf r n _]
    congr 1
    simp only [toll]
    rw [lintegral_withDensity_eq_lintegral_mul _ hs hm, tsum_congr fun o => lintegral_withDensity_eq_lintegral_mul _ (hf o) hm, ← lintegral_tsum fun o => ((hf o).mul hm).aemeasurable]
    exact lintegral_congr fun θ => by simp only [Pi.mul_apply]; rw [ENNReal.tsum_mul_right]

/-! ### A way back -/

/-- What was done and seen since the first weights were last put back. -/
def since : List ((Bool × I) × O) → List (I × O)
  | [] => []
  | s :: H => (s.1.2, s.2) :: if s.1.1 then [] else since H

/-- Any process at all, with a button: `(true, i)` puts the first weights back, for a fee `e`, and then does `i`. The world stays, and what was seen is remembered. -/
noncomputable def back (X : Process Θ I O) (e : ℝ≥0∞) : Process Θ (Bool × I) O where
  p a H := X.p a.2 (if a.1 then [] else since H)
  g a H θ := X.g a.2 (if a.1 then [] else since H) θ + if a.1 then e else 0
  p_meas a H o := X.p_meas _ _ o
  g_meas a H := (X.g_meas _ _).add measurable_const
  p_one a H θ := X.p_one _ _ θ

variable {e : ℝ≥0∞} {σ r : List ((Bool × I) × O) → Bool × I} {stop : List ((Bool × I) × O) → Prop}

/-- What came after the history at which `stop` first held. -/
noncomputable def after (stop : List ((Bool × I) × O) → Prop) : List ((Bool × I) × O) → Option (List ((Bool × I) × O))
  | [] => none
  | s :: H => match after stop H with
    | some G => some (s :: G)
    | none => if stop (s :: H) then some [] else none

/-- The oldest practice of a history gets the mark `b`. -/
def mark (b : Bool) : List ((Bool × I) × O) → List ((Bool × I) × O)
  | [] => []
  | [s] => [((b, s.1.2), s.2)]
  | s :: t :: G => s :: mark b (t :: G)

/-- **A false start that is taken back.** Follow `σ`. If `stop` ever holds, put the first weights back and do from then on what `r` does from the start of a life, as if nothing had been. -/
noncomputable def trying (σ : List ((Bool × I) × O) → Bool × I) (stop : List ((Bool × I) × O) → Prop) (r : List ((Bool × I) × O) → Bool × I) (H : List ((Bool × I) × O)) : Bool × I :=
  match after stop H with
  | none => σ H
  | some [] => (true, (r []).2)
  | some (s :: G) => r (mark (r []).1 (s :: G))

/-- The oldest practice began with the first weights. -/
def Anew : List ((Bool × I) × O) → Prop
  | [] => True
  | [s] => s.1.1 = true
  | _ :: t :: G => Anew (t :: G)

omit [Countable O] [MeasurableSpace Θ] in
lemma after_app {H0 : List ((Bool × I) × O)} (h : after stop H0 = some []) : ∀ G, after stop (G ++ H0) = some G
  | [] => h
  | s :: G => by rw [List.cons_append, after, after_app h G]

omit [Countable O] [MeasurableSpace Θ] in
lemma since_mark (b : Bool) : ∀ G : List ((Bool × I) × O), since (mark b G) = since G
  | [] => rfl
  | [s] => by simp [mark, since]
  | s :: t :: G => by rw [mark, since, since_mark b (t :: G)]; rfl

omit [Countable O] [MeasurableSpace Θ] in
lemma since_app (H0 : List ((Bool × I) × O)) : ∀ G, Anew G → G ≠ [] → since (G ++ H0) = since G
  | [], _, h => absurd rfl h
  | [s], h, _ => by rw [Anew] at h; simp [since, h]
  | s :: t :: G, h, _ => by rw [List.cons_append, since, since_app H0 (t :: G) h (by simp)]; rfl

omit [Countable O] in
lemma like_app (b : Bool) (H0 : List ((Bool × I) × O)) (θ : Θ) : ∀ G, Anew G → (X.back e).like (G ++ H0) θ = (X.back e).like H0 θ * (X.back e).like (mark b G) θ
  | [], _ => by simp [mark, like]
  | [s], h => by rw [Anew] at h; simp [mark, like, back, h, since]
  | s :: t :: G, h => by
    rw [List.cons_append, like, like_app b H0 θ (t :: G) h, mark, like, mul_assoc]
    simp only [back, since_app H0 (t :: G) h (by simp), since_mark]

lemma like_g_meas (a : Bool × I) (H H' : List ((Bool × I) × O)) : Measurable fun θ => (X.back e).like H θ * (X.back e).g a H' θ := (like_meas H).mul ((X.back e).g_meas a H')

/-- After the false start the plan loses what `r` loses from the start of a life, in the worlds that are left, and one fee. -/
lemma play_after {H0 : List ((Bool × I) × O)} (h : after stop H0 = some []) : ∀ n G, Anew G →
    (X.back e).play μ (trying σ stop r) n (G ++ H0) ≤ (X.back e).play (μ.withDensity ((X.back e).like H0)) r n (mark (r []).1 G) + if G = [] then e * (X.back e).mass μ H0 else 0
  | 0, _, _ => zero_le
  | n + 1, [], _ => by
    have hp : trying σ stop r H0 = (true, (r []).2) := by rw [trying, h]
    rw [List.nil_append, play, play, hp, ite_eq_left rfl, add_right_comm]
    refine add_le_add ?_ (tsum_le_tsum fun o => ?_)
    · rw [toll, toll, mark, lintegral_withDensity_eq_lintegral_mul₀ (like_meas _).aemeasurable (like_g_meas _ _ _).aemeasurable, mass, ← lintegral_const_mul _ (like_meas _), ← lintegral_add_right _ ((like_meas _).const_mul _)]
      refine lintegral_mono fun θ => ?_
      simp only [back, like, one_mul, Pi.mul_apply, ite_true, since]
      rw [ite_self, mul_add, mul_add, mul_comm e]
      exact add_le_add le_self_add le_rfl
    · have := play_after h n [((true, (r []).2), o)] rfl
      rwa [ite_eq_right (by simp), add_zero] at this
  | n + 1, t :: G, ha => by
    have hp : trying σ stop r (t :: G ++ H0) = r (mark (r []).1 (t :: G)) := by rw [trying, after_app h]
    rw [play, play, hp, ite_eq_right (by simp), add_zero]
    refine add_le_add ?_ (tsum_le_tsum fun o => ?_)
    · rw [toll, toll, lintegral_withDensity_eq_lintegral_mul₀ (like_meas _).aemeasurable (like_g_meas _ _ _).aemeasurable]
      refine le_of_eq (lintegral_congr fun θ => ?_)
      rw [like_app (r []).1 H0 θ _ ha, Pi.mul_apply, mul_assoc]
      simp only [back, since_app H0 (t :: G) ha (by simp), since_mark]
    · have := play_after h n ((r (mark (r []).1 (t :: G)), o) :: t :: G) ha
      rwa [ite_eq_right (by simp), add_zero] at this

/-- **What a false start loses**: all that `σ` loses until `stop` holds, for ever if it never does, and then the fee. -/
noncomputable def start (Y : Process Θ (Bool × I) O) (μ : Measure Θ) (e : ℝ≥0∞) (σ : List ((Bool × I) × O) → Bool × I) (stop : List ((Bool × I) × O) → Prop) : ℕ → List ((Bool × I) × O) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, H => Y.toll μ (σ H) H + ∑' o, if stop ((σ H, o) :: H) then e * Y.mass μ ((σ H, o) :: H) else start Y μ e σ stop n ((σ H, o) :: H)

/-- Chance in world `θ` that `stop` holds within `n` episodes. -/
noncomputable def stops (Y : Process Θ (Bool × I) O) (σ : List ((Bool × I) × O) → Bool × I) (stop : List ((Bool × I) × O) → Prop) : ℕ → List ((Bool × I) × O) → Θ → ℝ≥0∞
  | 0, _, _ => 0
  | n + 1, H, θ => ∑' o, Y.p (σ H) H θ o * if stop ((σ H, o) :: H) then 1 else stops Y σ stop n ((σ H, o) :: H) θ

lemma stops_meas {Y : Process Θ (Bool × I) O} : ∀ n H, Measurable (stops Y σ stop n H)
  | 0, _ => measurable_const
  | n + 1, H => Measurable.tsum fun o => (Y.p_meas _ _ _).mul (by split_ifs; exacts [measurable_const, stops_meas n _])

lemma stops_le {Y : Process Θ (Bool × I) O} : ∀ n H θ, stops Y σ stop n H θ ≤ 1
  | 0, _, _ => zero_le
  | n + 1, H, θ => by
    rw [stops]
    refine (tsum_le_tsum fun o => mul_le_of_le_one_right (b := if stop ((σ H, o) :: H) then 1 else stops Y σ stop n ((σ H, o) :: H) θ) zero_le ?_).trans_eq (Y.p_one (σ H) H θ)
    split_ifs
    exacts [le_rfl, stops_le n _ θ]

/-- The whole plan: the false start, and then `r` in the worlds and as often as the start is taken back. -/
lemma play_trying {N : ℕ} : ∀ n H, n ≤ N → after stop H = none →
    (X.back e).play μ (trying σ stop r) n H ≤ start (X.back e) μ e σ stop n H + (X.back e).play (μ.withDensity fun θ => (X.back e).like H θ * stops (X.back e) σ stop n H θ) r N []
  | 0, _, _, _ => zero_le
  | n + 1, H, hn, h => by
    set Y := X.back e
    have hp : trying σ stop r H = σ H := by rw [trying, h]
    have hf : ∀ o, Measurable fun θ => Y.like ((σ H, o) :: H) θ * if stop ((σ H, o) :: H) then 1 else stops Y σ stop n ((σ H, o) :: H) θ :=
      fun o => (like_meas _).mul (by split_ifs; exacts [measurable_const, stops_meas n _])
    have hs : (fun θ => Y.like H θ * stops Y σ stop (n + 1) H θ) = fun θ => ∑' o, Y.like ((σ H, o) :: H) θ * if stop ((σ H, o) :: H) then 1 else stops Y σ stop n ((σ H, o) :: H) θ := by
      funext θ; simp only [stops, like]; rw [← ENNReal.tsum_mul_left]; exact tsum_congr fun o => (mul_assoc _ _ _).symm
    rw [play, start, hp, add_assoc, hs, ← play_sum hf, ← tsum_add]
    refine add_le_add le_rfl (tsum_le_tsum fun o => ?_)
    by_cases hst : stop ((σ H, o) :: H)
    · have h1 : after stop ((σ H, o) :: H) = some [] := by rw [after, h]; exact ite_eq_left hst
      have h2 := play_after (X := X) (e := e) (μ := μ) (σ := σ) (r := r) h1 n [] trivial
      rw [List.nil_append, ite_eq_left rfl, mark, add_comm] at h2
      simp only [ite_eq_left hst, mul_one]
      exact h2.trans (add_le_add le_rfl (play_longer' _ (by omega) _))
    · have h1 : after stop ((σ H, o) :: H) = none := by rw [after, h]; exact ite_eq_right hst
      simp only [ite_eq_right hst]
      exact play_trying n _ (by omega) h1

/-- The false start in the true world loses no more than `σ`, and the fee. -/
lemma start_le {Y : Process Θ (Bool × I) O} : ∀ n H, start Y μ e σ stop n H ≤ Y.play μ σ n H + e * Y.mass μ H
  | 0, _ => zero_le
  | n + 1, H => by
    rw [start, play, add_assoc, ← mass_split (X := Y) (σ H) H, ← ENNReal.tsum_mul_left, ← tsum_add]
    refine add_le_add le_rfl (tsum_le_tsum fun o => ?_)
    split_ifs
    · exact le_add_self
    · exact start_le n _

/-- **The weight of the truth is paid on false starts only.** Any process with a way back to the first weights. The belief is `w ν + ρ`: `ν` the truth, `ρ` the rest. Losses count from the best of each world. The rule `r` loses by the belief at most `ε` more than the plan "try `σ` until `stop`; then go back and do what `r` does".
`σ` is any plan, for one the best plan for the truth. `stop` is any test on what is seen; `p` is the chance that it is wrong in a true world.
Then the true loss of `r` is at most that of `σ`, the fee, `p` times itself, and `1 / w` times what the false start loses in the other worlds until the test ends it. -/
theorem false_start [IsProbabilityMeasure ν] {w : ℝ≥0∞} (hμ : μ = w • ν + ρ) {N : ℕ} (hfin : (X.back e).play ρ r N [] ≠ ⊤) {ε p : ℝ≥0∞} (hr : (X.back e).play μ r N [] ≤ (X.back e).play μ (trying σ stop r) N [] + ε)
    (hp : ∀ᵐ θ ∂ν, stops (X.back e) σ stop N [] θ ≤ p) :
    w * (X.back e).play ν r N [] ≤ w * ((X.back e).play ν σ N [] + e + p * (X.back e).play ν r N []) + (start (X.back e) ρ e σ stop N [] + ε) := by
  set Y := X.back e
  have h1 : Y.play ν (trying σ stop r) N [] ≤ Y.play ν σ N [] + e + p * Y.play ν r N [] := by
    refine (play_trying N [] le_rfl rfl).trans (add_le_add ((start_le N []).trans (by rw [mass_nil, measure_univ, mul_one])) ?_)
    rw [← play_smul]
    refine play_mono ?_ _ _ _
    rw [← withDensity_const]
    exact withDensity_mono (hp.mono fun θ h => by simpa [like] using h)
  have h2 : Y.play ρ (trying σ stop r) N [] ≤ start Y ρ e σ stop N [] + Y.play ρ r N [] := by
    refine (play_trying N [] le_rfl rfl).trans (add_le_add le_rfl (play_mono ?_ _ _ _))
    conv_rhs => rw [← withDensity_one (μ := ρ)]
    exact withDensity_mono (Filter.Eventually.of_forall fun θ => by simpa [like] using stops_le (Y := Y) N [] θ)
  rw [hμ, play_add, play_smul, play_add, play_smul] at hr
  refine (ENNReal.add_le_add_iff_right hfin).1 (hr.trans ?_)
  calc _ ≤ w * (Y.play ν σ N [] + e + p * Y.play ν r N []) + (start Y ρ e σ stop N [] + Y.play ρ r N []) + ε := by gcongr
    _ = _ := by ring

end FalseStart

/-! ### Neither can be spared -/

namespace Gamble

/-- The gamble was taken before. -/
def Tried (H : List (Bool × Unit)) : Prop := ∃ s ∈ H, s.1 = true

lemma tried_nil : ¬ Tried [] := by simp [Tried]

lemma tried_cons (i : Bool) (o : Unit) (H : List (Bool × Unit)) : Tried ((i, o) :: H) ↔ i = true ∨ Tried H := by simp [Tried]

/-- One gamble (`true`) beside holding (`false`). In the true world holding loses `a` an episode, the gamble loses `b` once, and after it nothing is lost. In the other world holding loses nothing, the gamble loses `b` each time, and from the first on `c` is lost in every episode. -/
noncomputable def game (a b c : ℝ≥0∞) : Process Bool Bool Unit where
  p _ _ _ _ := 1
  g i H θ := if θ then (if Tried H then 0 else if i then b else a) else (if i then b else 0) + if i = true ∨ Tried H then c else 0
  p_meas _ _ _ := measurable_const
  g_meas _ _ := measurable_of_finite _
  p_one _ _ _ := by simp

/-- The belief: weight `w` on the true world. -/
noncomputable def belief (w : ℝ≥0∞) : Measure Bool := w • Measure.dirac true + (1 - w) • Measure.dirac false

variable {a b c w : ℝ≥0∞} {N : ℕ}

lemma like_one (H : List (Bool × Unit)) (θ : Bool) : (game a b c).like H θ = 1 := by
  induction H with
  | nil => rfl
  | cons s H ih => rw [like, ih]; simp [game]

lemma toll_eq (i : Bool) (H : List (Bool × Unit)) : (game a b c).toll (belief w) i H = w * (game a b c).g i H true + (1 - w) * (game a b c).g i H false := by
  simp [toll, belief, like_one, lintegral_dirac]

/-- After the gamble. -/
lemma tried_ge (σ : List (Bool × Unit) → Bool) : ∀ n H, (Tried H) → n * ((1 - w) * c) ≤ (game a b c).play (belief w) σ n H
  | 0, _, _ => by simp
  | n + 1, H, h => by
    rw [play, tsum_fintype, Fintype.sum_unique, toll_eq]
    have h1 := tried_ge σ n ((σ H, default) :: H) ((tried_cons ..).2 (.inr h))
    have h2 : (1 - w) * c ≤ (1 - w) * (game a b c).g (σ H) H false := by gcongr; simp [game, h]
    calc _ = (1 - w) * c + n * ((1 - w) * c) := by push_cast; ring
      _ ≤ _ := add_le_add (h2.trans le_add_self) h1

/-- By the belief no plan loses less than holding, if the gamble is not worth it for any number of episodes. -/
lemma hold_best (hw : w ≤ 1) (h : ∀ k ≤ N, k * (w * a) ≤ b + k * ((1 - w) * c)) (σ : List (Bool × Unit) → Bool) : ∀ n ≤ N, ∀ H, (¬ Tried H) → n * (w * a) ≤ (game a b c).play (belief w) σ n H
  | 0, _, _, _ => by simp
  | n + 1, hn, H, hH => by
    rw [play, tsum_fintype, Fintype.sum_unique, toll_eq]
    cases hs : σ H with
    | true =>
      have h1 := tried_ge (a := a) (b := b) (c := c) (w := w) σ n ((true, default) :: H) ((tried_cons ..).2 (.inl rfl))
      refine (h _ hn).trans ?_
      calc _ = (w + (1 - w)) * b + (1 - w) * c + n * ((1 - w) * c) := by rw [add_tsub_cancel_of_le hw]; push_cast; ring
        _ = w * b + (1 - w) * (b + c) + n * ((1 - w) * c) := by ring
        _ ≤ _ := add_le_add (le_of_eq (by simp [game, hH])) h1
    | false =>
      have h1 := hold_best hw h σ n (by omega) ((false, default) :: H) (by simpa [tried_cons] using hH)
      calc _ = w * a + n * (w * a) := by push_cast; ring
        _ ≤ _ := add_le_add (by simp [game, hH]) h1

lemma hold_play : ∀ n H, (¬ Tried H) → (game a b c).play (belief w) (fun _ => false) n H = n * (w * a) ∧ (game a b c).play (Measure.dirac true) (fun _ => false) n H = n * a
  | 0, _, _ => by simp [play]
  | n + 1, H, hH => by
    have ih := hold_play n ((false, default) :: H) (by simpa [tried_cons] using hH)
    rw [play, play, tsum_fintype, Fintype.sum_unique, tsum_fintype, Fintype.sum_unique, toll_eq, toll, lintegral_dirac, like_one, ih.1, ih.2]
    constructor <;> simp [game, hH] <;> push_cast <;> ring

lemma gamble_play : ∀ n H, (game a b c).play (Measure.dirac true) (fun _ => true) (n + 1) H = if Tried H then 0 else b := by
  have h0 : ∀ n H, (Tried H) → (game a b c).play (Measure.dirac true) (fun _ => true) n H = 0 := fun n => by
    induction n with
    | zero => exact fun _ _ => rfl
    | succ n ih =>
      intro H h
      rw [play, tsum_fintype, Fintype.sum_unique, ih _ ((tried_cons ..).2 (.inl rfl)), toll, lintegral_dirac, like_one]
      simp [game, h]
  intro n H
  split_ifs with h
  · exact h0 _ _ h
  · rw [play, tsum_fintype, Fintype.sum_unique, h0 n _ ((tried_cons ..).2 (.inl rfl)), toll, lintegral_dirac, like_one]
    simp [game, h]

/-- **`1 / w` on the false start is needed, and nothing more.** Nothing is spoilt here: holding is always there, for nothing, if the gamble fails. With `b = N w a` holding is a best plan by the belief. In the true world it loses `N a = b / w`, and the gamble `b`.
For the plan "gamble once, then hold" `false_start` gives `b` and `1 / w` times the gamble in the other world, `(1 - w) b`: together `b / w`, exactly. -/
theorem sharp (hw : w ≤ 1) (hb : b = N * (w * a)) (hN : 0 < N) :
    (∀ σ, (game a b 0).play (belief w) (fun _ => false) N [] ≤ (game a b 0).play (belief w) σ N []) ∧ (game a b 0).play (Measure.dirac true) (fun _ => true) N [] = b ∧
      w * (game a b 0).play (Measure.dirac true) (fun _ => false) N [] = w * b + (1 - w) * b := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  refine ⟨fun σ => ?_, by rw [gamble_play, ite_eq_right tried_nil], ?_⟩
  · rw [(hold_play _ [] tried_nil).1]
    exact hold_best hw (fun k hk => by rw [hb]; refine le_trans ?_ le_self_add; gcongr) σ _ le_rfl [] tried_nil
  · rw [(hold_play (w := w) _ [] tried_nil).2, ← add_mul, add_tsub_cancel_of_le hw, one_mul, hb]; ring

/-- **Without a way back.** Now the gamble is free where it is right, and where it is wrong it loses `c` in every episode for ever. If `w a ≤ (1 - w) c`, holding is a best plan by the belief, for a life of any length. In the true world it loses `N a`, and the gamble nothing. What is lost in the other world until all is known is `c`, once. -/
theorem spoilt (hw : w ≤ 1) (hc : w * a ≤ (1 - w) * c) (hN : 0 < N) :
    (∀ σ, (game a 0 c).play (belief w) (fun _ => false) N [] ≤ (game a 0 c).play (belief w) σ N []) ∧ (game a 0 c).play (Measure.dirac true) (fun _ => true) N [] = 0 ∧ (game a 0 c).play (Measure.dirac true) (fun _ => false) N [] = N * a := by
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  refine ⟨fun σ => ?_, by rw [gamble_play, ite_eq_right tried_nil], (hold_play (w := w) _ [] tried_nil).2⟩
  rw [(hold_play _ [] tried_nil).1]
  exact hold_best hw (fun k _ => by rw [zero_add]; gcongr) σ _ le_rfl [] tried_nil

end Gamble

end Process
end Practice
end Bamdp

#print axioms Bamdp.Practice.Process.false_start
#print axioms Bamdp.Practice.Process.Gamble.sharp
#print axioms Bamdp.Practice.Process.Gamble.spoilt
