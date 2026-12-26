import BamdpFalseStart

/-!
# Where the additive form of `false_start` comes from

* `regret`: any process, no way back, no test. If the belief is `w ν + ρ` and `r` is within `ε` of a plan `σ` by the belief, then
  `w * (true loss of r) + (loss of r in the rest) ≤ w * (true loss of σ) + (loss of σ in the rest) + ε`.
  So `1 / w` falls on what `σ` loses in the other worlds **beyond what `r` loses there**. That is all that `false_start` uses of the rule; the way back and the test only bound that difference, for one plan.
* `regret_best`: with any lower bound `m` on what a plan loses in the rest, the factor falls on the regret of `σ` there.
* `spoilt_seen`: `spoilt` as it was meant. In the `game` of `BamdpFalseStart` an outcome is `Unit`: no plan ever sees which world it is in, so a way back would not help there either (`false_start.py`). Here the gamble shows the world at once, and holding is still a best plan by the belief. With a button, free of charge, a best plan loses only `1 / N` of that, by the belief, at `w a = (1 - w) c` (`false_start.py`).
* `spoilt` is no exception to `regret`: there the regret of the gamble in the other world is `N c`, and `regret` is an equality at the edge, `spoilt_regret`.
-/

open MeasureTheory
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
namespace Bamdp
namespace Practice
namespace Process
namespace Review

variable {Θ I O : Type*} [MeasurableSpace Θ] {X : Process Θ I O} {μ ν ρ : Measure Θ}

/-- **The additive form, without a way back.** -/
theorem regret {w ε : ℝ≥0∞} (hμ : μ = w • ν + ρ) {N : ℕ} {r σ : List (I × O) → I} (hr : X.play μ r N [] ≤ X.play μ σ N [] + ε) :
    w * X.play ν r N [] + X.play ρ r N [] ≤ w * X.play ν σ N [] + X.play ρ σ N [] + ε := by
  rwa [hμ, play_add, play_smul, play_add, play_smul] at hr

/-- `1 / w` falls on the regret in the other worlds: `m` is anything that every plan loses there. -/
theorem regret_best {w ε m : ℝ≥0∞} (hμ : μ = w • ν + ρ) {N : ℕ} {r σ : List (I × O) → I} (hr : X.play μ r N [] ≤ X.play μ σ N [] + ε) (hm : m ≤ X.play ρ r N []) (hmt : m ≠ ⊤) :
    w * X.play ν r N [] ≤ w * X.play ν σ N [] + (X.play ρ σ N [] - m) + ε := by
  have h := (add_le_add (le_refl (w * X.play ν r N [])) hm).trans (regret hμ hr)
  by_cases hσ : m ≤ X.play ρ σ N []
  · refine (ENNReal.add_le_add_iff_right hmt).1 (h.trans (le_of_eq ?_))
    rw [show w * X.play ν σ N [] + (X.play ρ σ N [] - m) + ε + m = w * X.play ν σ N [] + (X.play ρ σ N [] - m + m) + ε by ring, tsub_add_cancel_of_le hσ]
  · rw [tsub_eq_zero_of_le (not_le.1 hσ).le, add_zero]
    refine (ENNReal.add_le_add_iff_right hmt).1 (h.trans ?_)
    rw [add_right_comm]; exact add_le_add le_rfl (not_le.1 hσ).le

open Gamble in
/-- In the world of `spoilt` the additive form holds and is sharp: `w * N a` on the left, the regret `(1 - w) N c` of the gamble on the right, equal where `w a = (1 - w) c`. -/
theorem spoilt_regret {a c w : ℝ≥0∞} {N : ℕ} (hw : w ≤ 1) (hc : w * a = (1 - w) * c) (hN : 0 < N) :
    w * (game a 0 c).play (Measure.dirac true) (fun _ => false) N [] = w * (game a 0 c).play (Measure.dirac true) (fun _ => true) N [] + (game a 0 c).play ((1 - w) • Measure.dirac false) (fun _ => true) N [] := by
  obtain ⟨-, h1, h2⟩ := spoilt hw hc.le hN
  have h3 : ∀ n H, (game a 0 c).play ((1 - w) • Measure.dirac false) (fun _ => true) n H = n * ((1 - w) * c) := fun n => by
    induction n with
    | zero => simp [play]
    | succ n ih =>
      intro H
      rw [play, tsum_fintype, Fintype.sum_unique, ih, toll, lintegral_smul_measure, lintegral_dirac, like_one, smul_eq_mul]
      simp [game]; ring
  rw [h1, h2, h3, ← hc]; ring

/-! ### Seen, and spoilt all the same -/

/-- The gamble was taken before. -/
def Took (H : List (Bool × Bool)) : Prop := ∃ s ∈ H, s.1 = true

lemma took_cons (i o : Bool) (H : List (Bool × Bool)) : Took ((i, o) :: H) ↔ i = true ∨ Took H := by simp [Took]

/-- The gamble (`true`) shows the world: the outcome is `true` if it is right. Holding shows nothing. Losses as in `Gamble.game a 0 c`. -/
noncomputable def open' (a c : ℝ≥0∞) : Process Bool Bool Bool where
  p i _ θ o := if o = (!i || θ) then 1 else 0
  g i H θ := if θ then (if i = true ∨ Took H then 0 else a) else (if i = true ∨ Took H then c else 0)
  p_meas _ _ _ := measurable_of_finite _
  g_meas _ _ := measurable_of_finite _
  p_one i _ θ := by simp

variable {a c w : ℝ≥0∞} {N : ℕ}

lemma open_toll (i : Bool) (H : List (Bool × Bool)) : (open' a c).toll (Gamble.belief w) i H = w * ((open' a c).like H true * (open' a c).g i H true) + (1 - w) * ((open' a c).like H false * (open' a c).g i H false) := by
  simp [toll, Gamble.belief, lintegral_dirac]

lemma open_split (i : Bool) (H : List (Bool × Bool)) (θ : Bool) : ∑' o, (open' a c).like ((i, o) :: H) θ = (open' a c).like H θ := by
  simp only [like]; rw [ENNReal.tsum_mul_left, (open' a c).p_one, mul_one]

lemma open_took (σ : List (Bool × Bool) → Bool) : ∀ n H, Took H → n * ((1 - w) * c) * (open' a c).like H false ≤ (open' a c).play (Gamble.belief w) σ n H
  | 0, _, _ => by simp
  | n + 1, H, h => by
    rw [play, open_toll]
    have h1 : ∀ o, n * ((1 - w) * c) * (open' a c).like ((σ H, o) :: H) false ≤ (open' a c).play (Gamble.belief w) σ n ((σ H, o) :: H) := fun o => open_took σ n _ ((took_cons ..).2 (.inr h))
    calc _ = (1 - w) * ((open' a c).like H false * c) + ∑' o, n * ((1 - w) * c) * (open' a c).like ((σ H, o) :: H) false := by rw [ENNReal.tsum_mul_left, open_split]; push_cast; ring
      _ ≤ _ := add_le_add (by simp [open', h]) (ENNReal.tsum_le_tsum h1)

lemma open_same : ∀ H, ¬ Took H → (open' a c).like H true = (open' a c).like H false
  | [], _ => rfl
  | (i, o) :: H, h => by
    rw [took_cons, not_or] at h
    rw [like, like, open_same H h.2]; simp [open', h.1]

lemma open_hold (hc : w * a ≤ (1 - w) * c) (σ : List (Bool × Bool) → Bool) : ∀ n H, ¬ Took H → n * (w * a) * (open' a c).like H true ≤ (open' a c).play (Gamble.belief w) σ n H
  | 0, _, _ => by simp
  | n + 1, H, h => by
    rw [play, open_toll]
    cases hs : σ H with
    | true =>
      have h1 : ∀ o, n * ((1 - w) * c) * (open' a c).like ((true, o) :: H) false ≤ (open' a c).play (Gamble.belief w) σ n ((true, o) :: H) := fun o => open_took σ n _ ((took_cons ..).2 (.inl rfl))
      calc _ ≤ (n + 1 : ℕ) * ((1 - w) * c) * (open' a c).like H false := by rw [open_same H h]; gcongr
        _ = (1 - w) * ((open' a c).like H false * c) + ∑' o, n * ((1 - w) * c) * (open' a c).like ((true, o) :: H) false := by rw [ENNReal.tsum_mul_left, open_split]; push_cast; ring
        _ ≤ _ := add_le_add (by simp [open']) (ENNReal.tsum_le_tsum h1)
    | false =>
      have h1 : ∀ o, n * (w * a) * (open' a c).like ((false, o) :: H) true ≤ (open' a c).play (Gamble.belief w) σ n ((false, o) :: H) := fun o => open_hold hc σ n _ (by simp [took_cons, h])
      calc _ = w * ((open' a c).like H true * a) + ∑' o, n * (w * a) * (open' a c).like ((false, o) :: H) true := by rw [ENNReal.tsum_mul_left, open_split]; push_cast; ring
        _ ≤ _ := add_le_add (by simp [open', h]) (ENNReal.tsum_le_tsum h1)

lemma open_plain (ν : Measure Bool) (i : Bool) {x : ℝ≥0∞} : ∀ n H, (∀ G, (∀ s ∈ G, s.1 = i) → (open' a c).toll ν i G = x * (open' a c).mass ν G) → (∀ s ∈ H, s.1 = i) → (open' a c).play ν (fun _ => i) n H = n * x * (open' a c).mass ν H
  | 0, _, _, _ => by simp [play]
  | n + 1, H, h, hH => by
    rw [play, h H hH, tsum_congr fun o => open_plain ν i n ((i, o) :: H) h (by simpa using hH), ENNReal.tsum_mul_left, mass_split]; push_cast; ring

/-- **Without a way back, although the gamble shows the world at once.** Holding is a best plan by the belief, among all that use what they see, and loses `N a` in the true world. The gamble loses nothing there. -/
theorem spoilt_seen (hc : w * a ≤ (1 - w) * c) :
    (∀ σ, (open' a c).play (Gamble.belief w) (fun _ => false) N [] ≤ (open' a c).play (Gamble.belief w) σ N []) ∧ (open' a c).play (Measure.dirac true) (fun _ => true) N [] = 0 ∧ (open' a c).play (Measure.dirac true) (fun _ => false) N [] = N * a := by
  have no : ∀ G : List (Bool × Bool), (∀ s ∈ G, s.1 = false) → ¬ Took G := fun G h ⟨s, h1, h2⟩ => by simp [h s h1] at h2
  have e1 : (open' a c).play (Measure.dirac true) (fun _ => false) N [] = N * a := by
    rw [open_plain _ false (x := a) N [] (fun G h => by simp [toll, mass, lintegral_dirac, open', no G h, mul_comm]) (by simp), mass_nil]; simp
  have e2 : (open' a c).play (Measure.dirac false) (fun _ => false) N [] = 0 := by
    rw [open_plain _ false (x := 0) N [] (fun G h => by simp [toll, lintegral_dirac, open', no G h]) (by simp)]; simp
  refine ⟨fun σ => ?_, ?_, e1⟩
  · have h := open_hold hc σ N [] (by simp [Took])
    rw [like, mul_one] at h
    refine le_trans (le_of_eq ?_) h
    rw [Gamble.belief, play_add, play_smul, play_smul, e1, e2]; ring
  · rw [open_plain _ true (x := 0) N [] (fun G h => by simp [toll, lintegral_dirac, open']) (by simp)]; simp

end Review
end Process
end Practice
end Bamdp

#print axioms Bamdp.Practice.Process.Review.regret
#print axioms Bamdp.Practice.Process.Review.regret_best
#print axioms Bamdp.Practice.Process.Review.spoilt_regret
#print axioms Bamdp.Practice.Process.Review.spoilt_seen
