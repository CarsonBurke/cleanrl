import BamdpEvidence

/-!
# When the believed laws of good courses and of duds are wrong

`BamdpEvidence` takes the two believed laws, `ν i true` for a good skill and `ν i false` for a dud, to be the true ones. Here the rule is still least price by that belief, and the courses follow any laws `ρ i`. A skill counts as a dud if it truly loses `d > a` or more in every practice, and as good if it truly comes to no better than what the belief takes a good skill to come to at worst. The main tie to the belief is `Open`: what a skill shows is not impossible by the law it is counted under. `told_wrong` also asks that believed duds lose at least `d` in every practice, that good skills truly come at least as low as believed (`l`), that the true skills are independent, and that every pattern of good and bad has weight in the prior, with bounded odds. Without it the belief has no answer to what it sees.

Good skills that start late:
* `Mixes`: the believed law of good courses is a mixture over start times: with weight `w m` the skill shows for `m` practices what a dud shows, and then anything.
* `silence`: then `n` practices count against a skill by `1 / tail n` at most, whatever they showed, with `tail n` the weight of starts at `n` or later. Without the mixture `n` silent practices count by `exp (n J)`.
* `waits`: so the rule does not settle for the steady skill while a skill has fewer than `n` practices (it may still turn to another skill for good) if `exp (T / N) L (1 + 1 / (lo tail n)) < (a - l) N`. `held` is the like for any bound on the evidence, `held_by` for any plan that pays: enough for patience, not needed for it.
* `seen_late`: after its start a good skill of weight `w` is ever taken for a dud at the odds `C` with chance at most `1 / (w C)`.
* `lost_for_good`: evidence above `limit` ends all practice of a skill that has not yet shown anything better than `a`, if believed duds lose `d > a`. What it would have shown later is never seen.
* `patience`: a dud is borne until twice the tail is below `1 / C`, and after that only by the chance that an earlier start still looks right (`bear`).
* `no_shelter`: for any agent. If a good skill shows nothing in its first `n i - 1` practices, an agent loses at least half of what that silence costs summed over the duds, or loses `g N / (2 exp (2 / e))` or more in some world.

Any true laws:
* `told_wrong`: the loss is at most the sum over duds of what the plan "go on while the believed odds are below `limit`" loses by the true law, and over good skills of `L + exp (T / N) L (1 + C / lo) + a N` times the true chance that the believed odds against it ever pass `C`.
* `dud_by`: the first is never more than `L`, the full building. It is at most `B (log limit + u) / v` if each practice adds in the mean `v > 0` to the log of `D / G` **by the true law** (`TellsBy`; `Tells` is the case that the law is right). With equal steps, by hand, `v = KL (true | G) - KL (true | D)`: the true dud must be nearer to the believed dud than to the believed good skill.
* `mistaken_by`: the second is at most `C ^ (-η)` times the product of the factors `κ k` by which practice `k` raises the mean of the odds to the power `η` by the true law (`Starts`).
* `coins_late`: a case with all hypotheses met: `K` skills, starts of any time up to `n`, wrong coins for the duds. The good skills must toss exactly the believed coins. As a number it is empty: at least twice what the better of building all and never trying loses (`coins_late_weak` in `review/rough/Shelter.lean`).

What each excludes. `silence`, `waits`: that silence outweighs the prior on starts. `told_wrong`: that a wrong law of duds costs more than building each dud once. `lost_for_good`: that a wrong law of good courses heals itself. `no_shelter`: a rule that finds late starters in every world for less than order silence times duds.

## Which weights on start times (by hand, checked by computing, not proved)
`waits` asks for the tail, and is enough but far from needed. What the price looks at is the slope: one more silent practice of a skill pays while its odds times `w n` times `a N` is above `d - a`. The scale-free tail `1 / (n + 1)` has `w n` of about `1 / n ^ 2`, so it waits for about `sqrt (o a N / (d - a))` practices, with `o` the odds, and not for `o a N / (d - a)`.
The least weights that wait for every start up to `M` are flat: `w m = c = (d - a) / (o a N)` each, somewhat more since a start must also be recognised, and the rest on `m = 0`. They fit in only if `c M < 1`, that is if `M (d - a) K < a N`: the silence of all duds together must cost less than the life by the steady skill.

## Is there a plainer rule?
Yes: practise skill after skill, drop each when the likelihood of the mixture against the dud law passes a level. By `silence` and `mistaken` it has the same two properties. It needs the same laws and weights, and a level by hand; the weights do the work, not the price. Raising the likelihoods to a power below 1 is no protection: `(D / G) ^ η ≤ C` is `D / G ≤ C ^ (1 / η)`, another hand-set level, and it stretches the practices of duds as it stretches those of late starters. It is left out.

## Computed (`benchmarks/bamdp_reference_v1/late_starts.py`, `wrong_laws.py`; jobs 47371, 47379, 47380, 47383, 47384; 600 lives each, forecasts written first)
34 skills, one good, `L` = 20, `a` = .5, uniform share, 1 nat a practice after the start. Loss, and share of lives that never find the good skill:
| `N`, true start | start known | expects 0 | tail `1 / (n + 1)` | flat 2 `c` | even on 0 to 19 |
|---|---|---|---|---|---|
| 500, 0 | 71, .06 | 75, .09 | 67, .02 | 80, .02 (starts to 5) | 312, .29 |
| 500, 10 | 251, .04 | 296, .98 | 324, .97 | 355, .94 | 320, .29 |
| 2,000, 0 | 76, .01 | 81, .02 | 70, .00 | 66, .00 | 350, .00 |
| 2,000, 10 | 263, .02 | 1033, .96 | 989, .83 | 417, .00 | 355, .00 |
| 2,000, 15 | - | 1065, .99 | 1104, .95 | 423, .00 | 342, .00 |
Never trying loses 250 and 1,000. Half on 0 and half on 10, true start 0 / 10: 73 / 272 and 73 / 299.
Growth believed 1/4, 1/2, 1, 2, 4 times the true one (`N` = 500): 207, 158, 141, 218, 272 at .3 nats, 126, 80, 74, 219, 267 at 1 nat. Too slow is cheap. From 2 times on a good skill adds evidence against itself, and is missed in .66 to 1.00 of lives.
34 duds that show growth are practised for the whole life.

## Limits
As in `BamdpEvidence`: signals are countable (finite in `patience`, `no_shelter`), losses in `[0, B]`, a success is seen at once and without noise, practice of one skill does not help another. During the silence a good skill shows exactly the dud's law; if it shows less than a dud, that is evidence of its own. `bear` with `limit` is loose: at the size of the table it says little below `L`, while duds were given 4 to 9 practices under the scale-free tail. The weights are part of the belief and no theorem here says that they are right. No claim that anything here is new.
-/

open MeasureTheory
open scoped BigOperators
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false

namespace Bamdp
namespace Practice
namespace WrongLaws
open Finset Price CommonLaw Grain Shares Evidence

/-! ### One skill, whose true law is `P` -/

section One
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {S : Skill E O B} {best : List O → ℝ} {T : ℕ} {L : ℝ} [MeasurableSingletonClass O] [Countable O]

/-- What a skill of the true law `P` can show is not impossible by the law `Q`. -/
def Open (S : Skill E O B) (Q P : Measure E) : Prop := ∀ h : List O, 0 < P.real (S.at_ h) → 0 < Q.real (S.at_ h)

/-- **The condition on duds.** Whatever was seen: one more practice adds, in the mean by the true law `P`, at least `v` to the believed evidence for a dud, the log of `D` over `G`, where no practice counts for more than `u`. -/
def TellsBy (S : Skill E O B) (G D P : Measure E) (T : ℕ) (v u : ℝ) : Prop :=
  ∀ h : List O, h.length < T → 0 < G.real (S.at_ h) → 0 < P.real (S.at_ h) → v * P.real (S.at_ h) ≤ ∫ e in S.at_ h, gain S G D u (S.out h.length e) h ∂P

/-- With the right law of duds this is `Tells`. -/
lemma tells_right {G D : Measure E} {v u : ℝ} (h : Tells S G D T v u) : TellsBy S G D D T v u := h

/-- The plan that stops at the odds `C` by the believed laws makes in the mean at most `(log C + u) / v` practices of a skill of the true law. -/
theorem tell_by {G D P : Measure E} [IsProbabilityMeasure G] [IsProbabilityMeasure D] [IsProbabilityMeasure P] {C v u : ℝ} (hC : 1 ≤ C) (hv : 0 < v) (hu : 0 ≤ u) (ho : Open S D P) (ht : TellsBy S G D P T v u) :
    v * ∫ e, ∑ k ∈ range T, on S (fair S G D C) e (k + 1) ∂P ≤ Real.log C + u := by
  set go := fair S G D C with hgo
  have nS : ∀ n, Nice fun e => ∑ k ∈ Ico n T, on S go e (k + 1) := fun n => Nice.sum fun _ _ => on_nice _
  have hl : ∀ h : List O, go h → 0 < P.real (S.at_ h) → 0 < G.real (S.at_ h) ∧ Real.log (D.real (S.at_ h) / G.real (S.at_ h)) ≤ Real.log C := fun h hg hP => by
    have hD := ho h hP
    have h1 : D.real (S.at_ h) ≤ C * G.real (S.at_ h) := hg
    have h2 : 0 < G.real (S.at_ h) := by
      refine lt_of_le_of_ne measureReal_nonneg fun h3 => ?_
      rw [← h3, mul_zero] at h1; linarith
    exact ⟨h2, Real.log_le_log (by positivity) ((div_le_iff₀ h2).2 hg)⟩
  have zero : ∀ h : List O, ¬ (go h ∧ gone go h) → ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, on S go e (k + 1) ∂P = 0 := fun h hg =>
    setIntegral_eq_zero_of_forall_eq_zero fun e he => sum_eq_zero fun k hk => on_off he hg (Nat.lt_succ_of_le (mem_Ico.1 hk).1)
  have main : ∀ d (h : List O), h.length + d = T → go h → 0 < P.real (S.at_ h) →
      v * ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, on S go e (k + 1) ∂P ≤ P.real (S.at_ h) * (Real.log C + u - Real.log (D.real (S.at_ h) / G.real (S.at_ h))) := fun d => by
    induction d with
    | zero =>
      intro h hd hg hP
      rw [show h.length = T by omega, Ico_self]
      simp only [sum_empty, integral_zero, mul_zero]
      exact mul_nonneg hP.le (by linarith [(hl h hg hP).2])
    | succ d ih =>
      intro h hd hg hP
      obtain ⟨hG, hle⟩ := hl h hg hP
      by_cases hg' : gone go h
      swap
      · rw [zero h fun h2 => hg' h2.2, mul_zero]; exact mul_nonneg hP.le (by linarith)
      have hT := ht h (by omega) hG hP
      have hi : IntegrableOn (fun e => gain S G D u (S.out h.length e) h) (S.at_ h) P := by
        by_contra h2
        rw [integral_undef h2] at hT; linarith [mul_pos hv hP]
      set ℓ := Real.log (D.real (S.at_ h) / G.real (S.at_ h)) with hℓ
      have h1 : ∫ e in S.at_ h, ∑ k ∈ Ico h.length T, on S go e (k + 1) ∂P = P.real (S.at_ h) + ∫ e in S.at_ h, ∑ k ∈ Ico (h.length + 1) T, on S go e (k + 1) ∂P := by
        rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun e => 1 + ∑ k ∈ Ico (h.length + 1) T, on S go e (k + 1)) fun e he => by
          dsimp only; rw [sum_eq_sum_Ico_succ_bot (by omega : h.length < T), on_next he, ite_eq_left ⟨hg, hg'⟩]]
        rw [integral_add (Nice.const 1).int.integrableOn (nS _).int.integrableOn, setIntegral_const, smul_eq_mul, mul_one]
      have h2 : ∫ e in S.at_ h, v * ∑ k ∈ Ico (h.length + 1) T, on S go e (k + 1) ∂P ≤ ∫ e in S.at_ h, (Real.log C + u - ℓ - gain S G D u (S.out h.length e) h) ∂P := by
        refine split_two h ((nS _).smul v).int.integrableOn ((Nice.const _).int.integrableOn.sub hi) fun o => ?_
        rw [integral_const_mul, setIntegral_congr_fun (Skill.at_meas _) (f := fun e => Real.log C + u - ℓ - gain S G D u (S.out h.length e) h) (g := fun _ => Real.log C + u - ℓ - gain S G D u o h) fun e he => by dsimp only; rw [show S.out h.length e = o from he.2], setIntegral_const, smul_eq_mul]
        rcases (measureReal_nonneg (μ := P) (s := S.at_ (o :: h))).eq_or_lt with h3 | h3
        · rw [← h3, zero_mul, setIntegral_measure_zero _ ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h3.symm), mul_zero]
        by_cases h4 : go (o :: h)
        · refine (ih (o :: h) (by rw [List.length_cons]; omega) h4 h3).trans (mul_le_mul_of_nonneg_left ?_ h3.le)
          have h6 : gain S G D u o h ≤ Real.log (D.real (S.at_ (o :: h)) / G.real (S.at_ (o :: h))) - ℓ := by rw [gain, ite_eq_right (hl _ h4 h3).1.ne']; exact min_le_right _ _
          linarith
        · have h5 := zero (o :: h) fun h2 => h4 h2.1
          rw [List.length_cons] at h5
          rw [h5, mul_zero]
          refine mul_nonneg h3.le ?_
          have h6 : gain S G D u o h ≤ u := by rw [gain]; split_ifs; exacts [le_rfl, min_le_left _ _]
          linarith
      rw [integral_const_mul, integral_sub (Nice.const _).int.integrableOn hi, setIntegral_const, smul_eq_mul] at h2
      rw [h1, mul_add]; linarith
  have one : ∀ μ : Measure E, IsProbabilityMeasure μ → μ.real (S.at_ []) = 1 := fun μ _ => probReal_univ
  have h2 := main T [] (by simp) (by rw [hgo, fair, one D ‹_›, one G ‹_›]; linarith) (by rw [one P ‹_›]; norm_num)
  rw [one P ‹_›, one D ‹_›, one G ‹_›] at h2
  have h3 : ∫ e in S.at_ [], ∑ k ∈ Ico ([] : List O).length T, on S go e (k + 1) ∂P = ∫ e, ∑ k ∈ range T, on S go e (k + 1) ∂P := by
    rw [show S.at_ [] = Set.univ from rfl, setIntegral_univ, List.length_nil, ← range_eq_Ico]
  rw [h3] at h2; simpa using h2

/-- What the plan loses on a dud of the true law: never more than to build it, and by the evidence if there is any. -/
theorem dud_by (hB : 0 ≤ B) (hS : Course S best T L) {G D P : Measure E} [IsProbabilityMeasure G] [IsProbabilityMeasure D] [IsProbabilityMeasure P] {C : ℝ} (hC : 1 ≤ C) :
    ∫ e, spend S (fair S G D C) T 0 e ∂P ≤ L ∧ ∀ v u, 0 < v → 0 ≤ u → Open S D P → TellsBy S G D P T v u → ∫ e, spend S (fair S G D C) T 0 e ∂P ≤ telling B L v u C := by
  set go := fair S G D C
  have h0 : ∫ e, spend S go T 0 e ∂P ≤ L := by
    have := integral_mono (μ := P) (spend_nice (S := S) (go := go) (T := T) 0).int (Nice.const L).int fun e => spend_le hS 0 e
    rwa [integral_const, probReal_univ, one_smul] at this
  refine ⟨h0, fun v u hv hu ho ht => le_min h0 ?_⟩
  have h1 := tell_by hC hv hu ho ht
  have h2 : ∫ e, spend S go T 0 e ∂P ≤ ∫ e, B * ∑ k ∈ range T, on S go e (k + 1) ∂P := by
    refine integral_mono (spend_nice _).int ((Nice.sum fun _ _ => on_nice _).smul B).int fun e => ?_
    dsimp only
    rw [spend, ← range_eq_Ico, mul_sum]
    exact sum_le_sum fun k _ => mul_le_mul_of_nonneg_right (S.loss_le k e) (on_mem e _).1
  rw [integral_const_mul] at h2
  exact h2.trans (mul_le_mul_of_nonneg_left (by rw [le_div_iff₀ hv]; linarith) hB)

/-- **The condition on good skills.** `P` is the true law. In the mean by `P`, practice number `k` raises the power `η` of the believed odds for a dud by a factor `κ k` at most. With the right law `P = G` it holds with `η = 1` and all `κ k = 1`.
A skill that starts late has `κ k > 1` at first. -/
def Starts (S : Skill E O B) (G D P : Measure E) (T : ℕ) (η : ℝ) (κ : ℕ → ℝ) : Prop :=
  ∀ h : List O, h.length < T → 0 < P.real (S.at_ h) → IntegrableOn (fun e => (D.real (S.at_ (S.out h.length e :: h)) / G.real (S.at_ (S.out h.length e :: h))) ^ η) (S.at_ h) P ∧
    ∫ e in S.at_ h, (D.real (S.at_ (S.out h.length e :: h)) / G.real (S.at_ (S.out h.length e :: h))) ^ η ∂P ≤ κ h.length * (D.real (S.at_ h) / G.real (S.at_ h)) ^ η * P.real (S.at_ h)

/-- The chance that a good skill of the true law ever looks like a dud at the odds `C`. -/
theorem mistaken_by {G D P : Measure E} [IsProbabilityMeasure G] [IsProbabilityMeasure D] [IsProbabilityMeasure P] {C η : ℝ} (hC : 0 < C) (hη : 0 < η) {κ : ℕ → ℝ} (hκ : ∀ k, 1 ≤ κ k) (ho : Open S G P) (ht : Starts S G D P T η κ) :
    C ^ η * ∫ e, (1 - on S (fair S G D C) e T) ∂P ≤ ∏ k ∈ range T, κ k := by
  set go := fair S G D C with hgo
  set ρ : List O → ℝ := fun h => (D.real (S.at_ h) / G.real (S.at_ h)) ^ η with hρ
  have hρ0 : ∀ h, 0 ≤ ρ h := fun h => Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _
  have hpr : ∀ s : Finset ℕ, 1 ≤ ∏ k ∈ s, κ k := fun s => by
    induction s using Finset.induction_on with
    | empty => simp
    | insert k s hk ih => rw [prod_insert hk]; exact one_le_mul_of_one_le_of_one_le (hκ k) ih
  have nS : Nice fun e => 1 - on S go e T := (Nice.const 1).sub (on_nice _)
  have main : ∀ d (h : List O), h.length + d = T → gone go h → C ^ η * ∫ e in S.at_ h, (1 - on S go e T) ∂P ≤ (∏ k ∈ Ico h.length T, κ k) * ρ h * P.real (S.at_ h) := fun d => by
    induction d with
    | zero =>
      intro h hd hg
      rw [setIntegral_eq_zero_of_forall_eq_zero fun e he => by rw [← hd, Nat.add_zero, on_at he, ite_eq_left hg, sub_self], mul_zero]
      exact mul_nonneg (mul_nonneg (zero_le_one.trans (hpr _)) (hρ0 h)) measureReal_nonneg
    | succ d ih =>
      intro h hd hg
      rcases (measureReal_nonneg (μ := P) (s := S.at_ h)).eq_or_lt with h3 | h3
      · rw [← h3, mul_zero, setIntegral_measure_zero _ ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h3.symm), mul_zero]
      by_cases h2 : go h
      · obtain ⟨hi, hstep⟩ := ht h (by omega) h3
        have h4 : ∫ e in S.at_ h, C ^ η * (1 - on S go e T) ∂P ≤ ∫ e in S.at_ h, (∏ k ∈ Ico (h.length + 1) T, κ k) * ρ (S.out h.length e :: h) ∂P := by
          refine split_two h (nS.smul _).int.integrableOn (hi.const_mul _) fun o => ?_
          rw [integral_const_mul, setIntegral_congr_fun (Skill.at_meas _) (f := fun e => (∏ k ∈ Ico (h.length + 1) T, κ k) * ρ (S.out h.length e :: h)) (g := fun _ => (∏ k ∈ Ico (h.length + 1) T, κ k) * ρ (o :: h)) fun e he => by dsimp only; rw [show S.out h.length e = o from he.2], setIntegral_const, smul_eq_mul, mul_comm (P.real _)]
          exact ih (o :: h) (by rw [List.length_cons]; omega) ⟨h2, hg⟩
        rw [integral_const_mul, integral_const_mul] at h4
        rw [prod_eq_prod_Ico_succ_bot (by omega : h.length < T)]
        refine h4.trans ((mul_le_mul_of_nonneg_left hstep (zero_le_one.trans (hpr _))).trans (le_of_eq ?_))
        ring
      · have hG := ho h h3
        have h5 : C ^ η ≤ ρ h := Real.rpow_le_rpow hC.le ((le_div_iff₀ hG).2 (not_le.1 h2).le) hη.le
        rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun _ => (1 : ℝ)) fun e he => by dsimp only; rw [on_off he (fun h3 => h2 h3.1) (by omega), sub_zero], setIntegral_const, smul_eq_mul, mul_one]
        refine mul_le_mul_of_nonneg_right (h5.trans (le_mul_of_one_le_left (hρ0 h) (hpr _))) measureReal_nonneg
  have h1 := main T [] (by simp) trivial
  have one : ∀ μ : Measure E, IsProbabilityMeasure μ → μ.real (S.at_ []) = 1 := fun μ _ => probReal_univ
  rw [hρ] at h1; dsimp only at h1
  rwa [one P ‹_›, one D ‹_›, one G ‹_›, div_one, Real.one_rpow, mul_one, mul_one, show S.at_ [] = Set.univ from rfl, setIntegral_univ, List.length_nil, ← range_eq_Ico] at h1

end One

/-! ### Many skills, whose true laws are `ρ` -/

section Many
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] [Countable O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)] {m : (I → Bool) → ℝ} {ρ : ∀ i, Measure (E i)} [hρ : ∀ i, IsProbabilityMeasure (ρ i)]

/-- What may happen is not impossible by the belief. -/
lemma open_ok (hm : ∀ b, 0 < m b) {b : I → Bool} (hop : ∀ i, Open (A i) (ν i (b i)) (ρ i)) (σ : List ((I × Bool) × O) → I × Bool) : ∀ᵐ ω ∂Measure.pi ρ, ∀ t, drawn m ν (fit A (hist (sees A) σ ω t)) ≠ 0 := by
  refine ae_all_iff.2 fun t => ?_
  rw [ae_iff]
  refine measure_mono_null (t := ⋃ H ∈ {H | drawn m ν (fit A H) = 0}, fit A H) (fun ω hω => ?_) ((measure_biUnion_null_iff (Set.to_countable _)).2 fun H hH => ?_)
  · have h1 : ω ∈ {ω' | hist (sees A) σ ω' t = hist (sees A) σ ω t} := rfl
    rw [cell] at h1
    exact Set.mem_biUnion (by simpa using hω) h1
  · have h1 := never_out hm b hH
    rw [fit, Measure.pi_pi, prod_eq_zero_iff] at h1 ⊢
    obtain ⟨i, hi, h2⟩ := h1
    refine ⟨i, hi, ?_⟩
    by_contra h3
    have := hop i (own i H) (ENNReal.toReal_pos h3 (measure_ne_top _ _))
    rw [measureReal_def, h2] at this; simp at this

/-- **What a price has ruled out while the evidence against a skill is below `C`.** A good skill comes to `l` at worst by the belief. Then its price is above `l` by `exp (T / N) L (1 + C / lo) / N` at most. The true law is not in it. -/
lemma trust [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) {j : I} (hS : Course (A j) (best j) (T j) (L j)) {lo hi C l x : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N) (hl : ∀ᵐ e ∂ν j true, Grain.low (A j) (best j) (T j) e ≤ l)
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hf : fair (A j) (ν j true) (ν j false) C (own j H)) (hx : 0 ≤ x) (hp : x ≤ news A (drawn m ν) (N / (N + 1)) best H j) :
    N * max 0 (x - l) ≤ Real.exp (T j / N) * (L j * (1 + C / lo)) := by
  obtain ⟨-, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have h2 := good_hope hB hm hS hlo ho h0 h1 hz hx hp fun _ => True
  have hon : ∀ e, on (A j) (fun _ => True) e (T j) = 1 := fun e => all_on fun _ _ => trivial
  simp only [hon, one_mul] at h2
  set g := (ν j true).real ((A j).at_ (own j H)) with hg
  set f := (ν j false).real ((A j).at_ (own j H)) with hf'
  have hfg : f ≤ C * g := hf
  have hg0 : 0 < g := by
    refine lt_of_le_of_ne measureReal_nonneg fun h3 => hz ?_
    have h4 : f = 0 := le_antisymm (by rw [← h3, mul_zero] at hfg; exact hfg) measureReal_nonneg
    rw [drawn, _root_.sum_apply]
    refine sum_eq_zero fun b _ => ?_
    rw [_root_.smul_apply, fit, Measure.pi_pi, prod_eq_zero (mem_univ j), smul_zero]
    have h5 : (ν j (b j)).real ((A j).at_ (own j H)) = 0 := by cases b j; exacts [h4, h3.symm]
    exact (measureReal_eq_zero_iff (measure_ne_top _ _)).1 h5
  have h3 : g * max 0 (x - l) ≤ ∫ e in (A j).at_ (own j H), max 0 (x - Grain.low (A j) (best j) (T j) e) ∂ν j true := by
    rw [← smul_eq_mul, hg, ← setIntegral_const]
    exact setIntegral_mono_ae (Nice.const _).int.integrableOn (low_nice hS hx).int.integrableOn (hl.mono fun e he => max_le_max le_rfl (by linarith))
  have h4 : ∀ k, ∫ e in (A j).at_ (own j H), spend (A j) (fun _ => True) (T j) 0 e ∂ν j k ≤ (ν j k).real ((A j).at_ (own j H)) * L j := fun k => by
    rw [← smul_eq_mul, ← setIntegral_const]
    exact integral_mono (spend_nice _).int.integrableOn (Nice.const _).int.integrableOn fun e => spend_le hS 0 e
  have hL : 0 ≤ L j := by
    obtain ⟨e⟩ := nonempty_of_isProbabilityMeasure (ν j true)
    exact (spend_nonneg (go := fun _ => True) (T := T j) 0 e).trans (spend_le hS 0 e)
  have hc : 0 ≤ (1 - (N : ℝ) / (N + 1)) / (N / (N + 1)) ^ T j := div_nonneg (by linarith) (by positivity)
  set c := (1 - (N : ℝ) / (N + 1)) / (N / (N + 1)) ^ T j
  have h5 : max 0 (x - l) ≤ c * (L j * (1 + C / lo)) := by
    refine le_of_mul_le_mul_left (h3.trans (h2.trans ?_)) hg0
    have h6 := mul_le_mul_of_nonneg_left ((h4 false).trans (mul_le_mul_of_nonneg_right hfg hL)) (one_div_nonneg.2 hlo.le)
    refine (mul_le_mul_of_nonneg_left (add_le_add (h4 true) h6) hc).trans (le_of_eq ?_)
    rw [← hg]; ring
  have hCl : 0 ≤ L j * (1 + C / lo) := by
    have : 0 ≤ C := by
      by_contra h7
      have := mul_neg_of_neg_of_pos (not_le.1 h7) hg0
      linarith [(measureReal_nonneg : 0 ≤ f)]
    positivity
  calc (N : ℝ) * max 0 (x - l) ≤ N * (c * (L j * (1 + C / lo))) := mul_le_mul_of_nonneg_left h5 hN'.le
    _ = N * c * (L j * (1 + C / lo)) := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (life_pow_le hN) hCl

/-- **The rule does not settle while the odds are fair.** As long as the evidence against skill `j` is below `C`, and the life `N` is long enough for that `C`, the rule does not settle for the steady skill `s`. -/
theorem held [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a : ℝ} (hs : ∀ h, best s h = a) {lo hi C l : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N) (hl : ∀ᵐ e ∂ν j true, Grain.low (A j) (best j) (T j) e ≤ l)
    (hlong : Real.exp (T j / N) * (L j * (1 + C / lo)) < (a - l) * N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r)
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hf : fair (A j) (ν j true) (ν j false) C (own j H)) : (r H).1 ≠ s := fun h2 => by
  obtain ⟨-, h1, -⟩ := life_discount hN
  have h0 : (0 : ℝ) ≤ N / (N + 1) := by positivity
  have ha : 0 ≤ a := by rw [← hs []]; exact ((hS s).mem []).1
  have h3 := hr.least H j
  rw [h2] at h3
  have h4 := trust hB hm (hS j) hlo ho hN hl hz hf ha ((steady_news h0 h1 hB (hS s) hs H).trans h3)
  have h5 := mul_le_mul_of_nonneg_left (le_max_right 0 (a - l)) (Nat.cast_nonneg (α := ℝ) N)
  linarith

/-- **Any plan that pays keeps a skill in play.** Take any way `go` to go on with skill `j` and stop by what it shows. After `H` the rule does not settle for the steady skill, if what the plan loses on a good skill, and on a dud by the odds, is below what it saves in the life on the good courses that it sees through. The rule needs not know the plan. -/
theorem held_by [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a : ℝ} (hs : ∀ h, best s h = a) {lo hi l : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N) (hl : ∀ᵐ e ∂ν j true, Grain.low (A j) (best j) (T j) e ≤ l)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (go : List O → Prop)
    (hpay : Real.exp (T j / N) * (∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j true + 1 / lo * ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j false) < (a - l) * N * ∫ e in (A j).at_ (own j H), on (A j) go e (T j) ∂ν j true) : (r H).1 ≠ s := fun h2 => by
  obtain ⟨-, h1, -⟩ := life_discount hN
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  have ha : 0 ≤ a := by rw [← hs []]; exact ((hS s).mem []).1
  have h3 := hr.least H j
  rw [h2] at h3
  have h4 := good_hope hB hm (hS j) hlo ho h0 h1 hz ha ((steady_news h0.le h1 hB (hS s) hs H).trans h3) go
  have h5 : (a - l) * ∫ e in (A j).at_ (own j H), on (A j) go e (T j) ∂ν j true ≤ ∫ e in (A j).at_ (own j H), on (A j) go e (T j) * max 0 (a - Grain.low (A j) (best j) (T j) e) ∂ν j true := by
    rw [← integral_const_mul]
    refine setIntegral_mono_ae ((on_nice _).smul _).int.integrableOn (nice_mul (on_nice _) (low_nice (hS j) ha)).int.integrableOn (hl.mono fun e he => ?_)
    have := mul_le_mul_of_nonneg_left ((by linarith : a - l ≤ a - Grain.low (A j) (best j) (T j) e).trans (le_max_right 0 _)) (on_mem (S := A j) (go := go) e (T j)).1
    dsimp only; linarith
  have hsp : ∀ k, 0 ≤ ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j k := fun k => integral_nonneg fun e => spend_nonneg 0 e
  set Y := ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j true + 1 / lo * ∫ e in (A j).at_ (own j H), spend (A j) go (T j) 0 e ∂ν j false
  have hY : 0 ≤ Y := add_nonneg (hsp true) (mul_nonneg (one_div_nonneg.2 hlo.le) (hsp false))
  have h6 := mul_le_mul_of_nonneg_left (h5.trans h4) hN'.le
  have h7 := mul_le_mul_of_nonneg_right (life_pow_le (T := T j) hN) hY
  linarith

/-- **What is let go stays let go.** Once the evidence against skill `j` is above `limit`, before it has shown anything better than `a`, it is never practised again. So nothing it would have shown later is seen, whatever its true law is. -/
theorem lost_for_good [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) (hd : ∀ᵐ e ∂ν j false, ∀ k, d ≤ (A j).loss k e) {lo hi : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N)
    {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) {ω : ∀ i, E i} (hz : ∀ t, drawn m ν (fit A (hist (sees A) r ω t)) ≠ 0) {t : ℕ} (hb : a < best j (own j (hist (sees A) r ω t)))
    (hf : ¬ fair (A j) (ν j true) (ν j false) (limit a d N hi) (own j (hist (sees A) r ω t))) (t' : ℕ) : own j (hist (sees A) r ω (t + t')) = own j (hist (sees A) r ω t) := by
  obtain ⟨-, h1, -⟩ := life_discount hN
  have h0 : (0 : ℝ) ≤ N / (N + 1) := by positivity
  have ha : 0 ≤ a := by rw [← hs []]; exact ((hS s).mem []).1
  induction t' with
  | zero => rfl
  | succ t' ih =>
    rw [← Nat.add_assoc, own_next, ite_eq_right fun h2 => hf ?_, ih]
    rw [← ih]
    refine let_go hB hm (hS j) hlo ho ha had hd hN (hz _) (by rw [ih]; exact hb) ?_
    have h3 := hr.least (hist (sees A) r ω (t + t')) s
    rw [h2] at h3
    exact h3.trans ((news_mem h0 h1 hB (fun i => (hS i).mem) _ s).2.trans (hs _).le)

/-- **The loss when the believed laws are wrong.** The rule is least price by the belief `m`, `ν`. The true courses follow any laws `ρ i`. They need not be in the belief, but for this: what the skill shows is not impossible by the law `ν i (b i)`.
Call a skill a dud (`b i` false) if it truly loses `d > a` or more in every practice, and good if by the belief it comes to `l i` or better and it truly comes to no better than `l i` (`hl`). So a skill that truly comes to something better than is believed of good skills is left out. It can be let in, at the price of `N` times the mean of `l i` less what it truly comes to, for each such skill (by hand: that much more is lost in an episode in which the rule holds). Some such price is needed: a skill believed to come just below `a` is not worth building, however good it truly is. Over `N` episodes the rule loses at most:
* for a dud, what the plan "go on while the believed odds are below `limit`" loses by the true law (`dud_by`: never more than `L i`);
* for a good skill `L i + exp (T i / N) L i (1 + C i / lo i)`, and `a N` times the true chance that the believed odds against it ever pass `C i` (`mistaken_by`). `C` is not of the rule: take any. -/
theorem told_wrong (hB : 0 ≤ B) (hm : ∀ b, 0 < m b) [IsFiniteMeasure (drawn m ν)] (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d : ℝ} (hs : ∀ h, best s h = a) (had : a < d) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e)
    {lo hi : I → ℝ} (hlo : ∀ i, 0 < lo i) (ho : ∀ i ≠ s, Odds m i (lo i) (hi i)) {b : I → Bool} (hop : ∀ i, Open (A i) (ν i (b i)) (ρ i)) (hdt : ∀ i ≠ s, b i = false → ∀ᵐ e ∂ρ i, ∀ k, d ≤ (A i).loss k e)
    {l : I → ℝ} (hl : ∀ i ≠ s, b i = true → (∀ᵐ e ∂ν i true, Grain.low (A i) (best i) (T i) e ≤ l i) ∧ ∀ᵐ e ∂ρ i, l i ≤ Grain.low (A i) (best i) (T i) e) {C : I → ℝ} (hC : ∀ i, 0 ≤ C i)
    {N : ℕ} (hN : 0 < N) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r) :
    behind A best (Measure.pi ρ) r N ≤ ∑ i ∈ univ.erase s, if b i = true then L i + Real.exp (T i / N) * (L i * (1 + C i / lo i)) + a * N * ∫ e, (1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i)) ∂ρ i
      else ∫ e, spend (A i) (fair (A i) (ν i true) (ν i false) (limit a d N (hi i))) (T i) 0 e ∂ρ i := by
  have : Nonempty I := ⟨s⟩
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  obtain ⟨-, h1, -⟩ := life_discount hN
  have h0 : (0 : ℝ) < N / (N + 1) := by positivity
  set β : ℝ := N / (N + 1) with hβd
  set μ := Measure.pi ρ with hμ
  have hbest : ∀ i h, 0 ≤ best i h ∧ best i h ≤ B := fun i => (hS i).mem
  have ha : 0 ≤ a := by rw [← hs []]; exact (hbest s []).1
  set G := news A (drawn m ν) β best with hG
  have hGm := news_mem (A := A) (Q := drawn m ν) h0.le h1 hB hbest
  have hGs : ∀ H, G H s = a := fun H => le_antisymm ((hGm H s).2.trans (hs _).le) (steady_news h0.le h1 hB (hS s) hs H)
  set x : List ((I × Bool) × O) → ℝ := fun H => G H (r H).1 with hx
  have hxa : ∀ H, 0 ≤ x H ∧ x H ≤ a := fun H => ⟨(hGm H _).1, (hr.least H s).trans (hGs H).le⟩
  have never : ∀ H, r H ≠ (s, true) := fun H h2 => by
    have := hr.practise H (by rw [h2]); rw [h2] at this; dsimp only at this; rw [hs] at this; exact absurd (hGs H) this.ne
  have cap : ∀ ω t i, (own i (hist (sees A) r ω t)).length ≤ T i := fun ω t => by
    induction t with
    | zero => exact fun i => Nat.zero_le _
    | succ t ih =>
      intro i
      rw [own_next]
      split_ifs with h2
      · rw [List.length_cons]
        by_contra h3
        have h4 := hr.practise (hist (sees A) r ω t) (by rw [h2])
        rw [h2] at h4
        exact absurd (done_price ((hS i).under _ _) h0.le h1 hB (by have := ih i; dsimp only; omega)) (not_le.2 h4)
      · exact ih i
  have none : ∀ ω t, own s (hist (sees A) r ω t) = [] := fun ω t => by
    induction t with
    | zero => rfl
    | succ t ih => rw [own_next, ite_eq_right (never _)]; exact ih
  have at_own : ∀ ω t i, ω i ∈ (A i).at_ (own i (hist (sees A) r ω t)) := fun ω t i => by
    have h2 : ω ∈ {ω' | hist (sees A) r ω' t = hist (sees A) r ω t} := rfl
    rw [cell] at h2; exact h2 i (Set.mem_univ i)
  set P : (∀ i, E i) → ℕ → ℝ := fun ω t => if (r (hist (sees A) r ω t)).2 then lost A best r ω t else 0 with hP
  have nP : ∀ t, Nice (P · t) := fun t => Price.hist_nice (A := A) (σ := r) (F := fun H ω => if (r H).2 then cost A best H (r H) ω else 0) (C := B) t
    (fun H => by split_ifs; exacts [cost_meas hbest H _, measurable_const]) fun H ω => by
      have := cost_mem (A := A) hbest H (r H) ω
      split_ifs; exacts [by rw [abs_of_nonneg this.1]; exact this.2, by rw [abs_zero]; exact hB]
  have paid : ∀ ω t, ∑ s ∈ range t, P ω s = ∑ i, ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) := fun ω t => by
    induction t with
    | zero => exact (sum_eq_zero fun i _ => rfl).symm
    | succ t ih =>
      rw [sum_range_succ, ih]
      have h2 : ∀ i, ∑ k ∈ range (own i (hist (sees A) r ω (t + 1))).length, (A i).loss k (ω i) = ∑ k ∈ range (own i (hist (sees A) r ω t)).length, (A i).loss k (ω i) + if i = (r (hist (sees A) r ω t)).1 then P ω t else 0 := fun i => by
        rw [own_next]
        obtain ⟨j, d, hm⟩ : ∃ j d, r (hist (sees A) r ω t) = (j, d) := ⟨_, _, rfl⟩
        have hl : lost A best r ω t = cost A best (hist (sees A) r ω t) (j, d) ω := by rw [lost, hm]
        simp only [hP, hl, cost, hm]
        by_cases hij : i = j
        · subst hij; cases d
          · simp
          · rw [ite_eq_left rfl, List.length_cons, sum_range_succ]; simp only [ite_true]
        · simp [hij, Ne.symm hij]
      rw [sum_congr rfl fun i _ => h2 i, sum_add_distrib, sum_ite_eq' univ, ite_eq_left (mem_univ _)]
  -- the evidence that a dud has shown while it was still practised
  set go : ∀ i, List O → Prop := fun i => fair (A i) (ν i true) (ν i false) (limit a d N (hi i)) with hgo
  set F : ∀ i, E i → ℝ := fun i e => if b i = true then L i else spend (A i) (go i) (T i) 0 e with hF
  have duds : ∀ᵐ ω ∂μ, ∀ i ≠ s, b i = false → ∀ k, d ≤ (A i).loss k (ω i) := by
    refine ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 fun hi => Filter.eventually_imp_distrib_left.2 fun hbi => ?_
    have h2 := (measurePreserving_eval ρ i).quasiMeasurePreserving.ae (p := fun e => ∀ k, d ≤ (A i).loss k e) (hdt i hi hbi)
    exact h2
  have paid_le : ∀ᵐ ω ∂μ, ∑ t ∈ range N, P ω t ≤ ∑ i ∈ univ.erase s, F i (ω i) := by
    filter_upwards [duds, open_ok hm hop r] with ω hω hsee
    rw [paid, ← add_sum_erase _ _ (mem_univ s), none, List.length_nil, range_zero, sum_empty, zero_add]
    refine sum_le_sum fun i hi' => ?_
    have his := ne_of_mem_erase hi'
    simp only [hF]
    split_ifs with hbi
    · exact (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω N i)) fun k _ _ => (A i).loss_nonneg k _).trans ((hS i).cost _)
    · have hdud := hω i his (by simpa using hbi)
      have h2 : ∀ t, ∀ k < (own i (hist (sees A) r ω t)).length, go i (shown (A i) (ω i) k) := fun t => by
        induction t with
        | zero => exact fun k hk => absurd hk (Nat.not_lt_zero k)
        | succ t ih =>
          intro k hk
          rw [own_next] at hk
          split_ifs at hk with h3
          · rw [List.length_cons] at hk
            rcases (Nat.lt_succ_iff.1 hk).lt_or_eq with h4 | h4
            · exact ih k h4
            · rw [h4, shown_at (at_own ω t i)]
              refine let_go hB (fun b => (hm b).le) (hS i) (hlo i) (ho i his) ha had (hd i his) hN (hsee t) ?_ ?_
              · exact had.trans_le ((hS i).real _ _ (at_own ω t i) d ((hdud 0).trans ((A i).loss_le 0 _)) hdud)
              · have := (hxa (hist (sees A) r ω t)).2
                simp only [hx, h3] at this; exact this
          · exact ih k hk
      rw [spend, ← range_eq_Ico]
      refine le_trans (sum_le_sum fun k hk => ?_) (sum_le_sum_of_subset_of_nonneg (range_mono (cap ω N i)) fun k _ _ => mul_nonneg ((A i).loss_nonneg k _) (on_mem _ _).1)
      rw [all_on fun l hl => h2 N l (by have := mem_range.1 hk; omega), mul_one]
  set D : I → (∀ i, E i) → ℕ → ℝ := fun j ω t => if b j = true then max 0 (x (hist (sees A) r ω t) - Grain.low (A j) (best j) (T j) (ω j)) else 0 with hD
  have D0 : ∀ j ω t, 0 ≤ D j ω t := fun j ω t => by simp only [hD]; split_ifs; exacts [le_max_left _ _, le_rfl]
  have each : ∀ᵐ ω ∂μ, ∀ t, lost A best r ω t - floor A ω ≤ P ω t + ∑ j ∈ univ.erase s, D j ω t := by
    filter_upwards [duds] with ω hω t
    have hsum : 0 ≤ ∑ j ∈ univ.erase s, D j ω t := sum_nonneg fun j _ => D0 j ω t
    have hfl : 0 ≤ floor A ω := le_ciInf fun p => (A p.1).loss_nonneg _ _
    by_cases h2 : (r (hist (sees A) r ω t)).2 = true
    · simp only [hP, h2, ite_true]; linarith
    · have h3 := hr.live (hist (sees A) r ω t) (by simpa using h2)
      have h4 : lost A best r ω t = x (hist (sees A) r ω t) := by rw [hx]; dsimp only; rw [h3, lost, cost, ite_eq_right h2]
      have h5 : lost A best r ω t - ∑ j ∈ univ.erase s, D j ω t ≤ floor A ω := le_ciInf fun p => by
        rw [h4]
        have h7 := (hxa (hist (sees A) r ω t)).2
        by_cases hps : p.1 = s
        · have h8 : a ≤ loses A p.1 p.2 ω := by
            obtain ⟨p1, p2⟩ := p
            dsimp only at hps ⊢; subst hps
            exact (hs _).symm.trans_le ((hS p1).saved p2 (ω p1))
          linarith
        by_cases hbp : b p.1 = true
        · have h6 : D p.1 ω t ≤ ∑ j ∈ univ.erase s, D j ω t := single_le_sum (f := fun j => D j ω t) (fun j _ => D0 j ω t) (mem_erase.2 ⟨hps, mem_univ _⟩)
          have h8 : x (hist (sees A) r ω t) - Grain.low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ D p.1 ω t := by simp only [hD, hbp, ite_true]; exact le_max_right _ _
          have h9 : Grain.low (A p.1) (best p.1) (T p.1) (ω p.1) ≤ loses A p.1 p.2 ω := low_le (hS p.1) p.2 (ω p.1)
          linarith
        · have h8 : d ≤ loses A p.1 p.2 ω := hω p.1 hps (by simpa using hbp) p.2
          linarith
      have h6 : P ω t = 0 := by simp only [hP]; rw [ite_eq_right h2]
      rw [h6]; linarith
  -- while its odds are fair a good skill is not left behind by much
  have goods : ∀ᵐ ω ∂μ, ∀ i ≠ s, b i = true → l i ≤ Grain.low (A i) (best i) (T i) (ω i) := by
    refine ae_all_iff.2 fun i => Filter.eventually_imp_distrib_left.2 fun hi => Filter.eventually_imp_distrib_left.2 fun hbi => ?_
    exact (measurePreserving_eval ρ i).quasiMeasurePreserving.ae (p := fun e => l i ≤ Grain.low (A i) (best i) (T i) e) (hl i hi hbi).2
  set W : ∀ i, E i → ℝ := fun i e => if b i = true then Real.exp (T i / N) * (L i * (1 + C i / lo i)) + a * N * (1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i)) else 0 with hW
  have hope : ∀ᵐ ω ∂μ, ∀ j ∈ univ.erase s, ∀ t, N * D j ω t ≤ W j (ω j) := by
    filter_upwards [goods, open_ok hm hop r] with ω hω hsee j hj' t
    have hj := ne_of_mem_erase hj'
    by_cases hbj : b j = true
    swap
    · simp [hD, hW, hbj]
    simp only [hD, hW, hbj, ite_true]
    have hlow := hω j hj hbj
    have hL : 0 ≤ L j := (spend_nonneg (go := go j) (T := T j) 0 (ω j)).trans (spend_le (hS j) 0 (ω j))
    have hE : 0 ≤ Real.exp (T j / N) * (L j * (1 + C j / lo j)) := mul_nonneg (Real.exp_pos _).le (mul_nonneg hL (add_nonneg zero_le_one (div_nonneg (hC j) (hlo j).le)))
    set H := hist (sees A) r ω t with hH
    set g' := fair (A j) (ν j true) (ν j false) (C j) with hg'
    have hon := on_mem (S := A j) (go := g') (ω j) (T j)
    by_cases hall : ∀ k < T j, g' (shown (A j) (ω j) k)
    · rw [all_on hall, sub_self, mul_zero, add_zero]
      rcases (cap ω t j).lt_or_eq with h2 | h2
      · have h3 := hall _ h2
        rw [shown_at (at_own ω t j)] at h3
        refine le_trans (mul_le_mul_of_nonneg_left (max_le_max le_rfl (by linarith)) hN'.le) (trust hB (fun b => (hm b).le) (hS j) (hlo j) (ho j hj) hN (hl j hj hbj).1 (hsee t) h3 (hxa H).1 (hr.least H j))
      · have h3 := low_eq (hS j) (at_own ω t j) h2.ge
        have h4 := (hr.least H j).trans (hGm H j).2
        rw [max_eq_left (by rw [← h3]; exact sub_nonpos.2 h4), mul_zero]; exact hE
    · have h2 : on (A j) g' (ω j) (T j) = 0 := by
        push Not at hall
        obtain ⟨k, hk, hk'⟩ := hall
        exact prod_eq_zero (mem_range.2 hk) (ite_eq_right hk')
      rw [h2, sub_zero, mul_one]
      have h3 : max 0 (x H - Grain.low (A j) (best j) (T j) (ω j)) ≤ a := max_le ha (by linarith [(Grain.low_mem (hS j) (ω j)).1, (hxa H).2])
      have := mul_le_mul_of_nonneg_left h3 hN'.le
      linarith
  have nF : ∀ i, Nice fun ω : ∀ i, E i => F i (ω i) := fun i => by
    simp only [hF]; split_ifs
    · exact Nice.const _
    · exact ⟨(spend_nice _).1.comp (measurable_pi_apply i), (spend_nice (S := A i) (go := go i) (T := T i) 0).2.imp fun C h ω => h _⟩
  have nW : ∀ i, Nice fun ω : ∀ i, E i => W i (ω i) := fun i => by
    have h2 : Nice (W i) := by
      simp only [hW]; split_ifs
      · exact (Nice.const _).add (((Nice.const 1).sub (on_nice _)).smul _)
      · exact Nice.const 0
    exact ⟨h2.1.comp (measurable_pi_apply i), h2.2.imp fun C h ω => h _⟩
  have total : ∀ᵐ ω ∂μ, ∑ t ∈ range N, (lost A best r ω t - floor A ω) ≤ ∑ i ∈ univ.erase s, (F i (ω i) + W i (ω i)) := by
    filter_upwards [each, hope, paid_le] with ω h2 h3 h4
    have h5 : ∑ t ∈ range N, ∑ j ∈ univ.erase s, D j ω t ≤ ∑ j ∈ univ.erase s, W j (ω j) := by
      rw [sum_comm]
      refine sum_le_sum fun j hj => ?_
      have h6 : ∑ t ∈ range N, (N : ℝ) * D j ω t ≤ N * W j (ω j) := (sum_le_sum fun t _ => h3 j hj t).trans (by rw [sum_const, card_range, nsmul_eq_mul])
      rw [← mul_sum] at h6
      exact le_of_mul_le_mul_left h6 hN'
    refine (sum_le_sum fun t _ => h2 t).trans ?_
    rw [sum_add_distrib, sum_add_distrib]; exact add_le_add h4 h5
  have h2 := integral_mono_ae (Nice.sum fun t _ => (lost_nice (A := A) hbest t).sub floor_nice).int (Nice.sum (s := univ.erase s) fun i _ => (nF i).add (nW i)).int total
  rw [integral_finsetSum _ fun t _ => ((lost_nice (A := A) hbest t).sub floor_nice).int, integral_finsetSum _ fun i _ => ((nF i).add (nW i)).int] at h2
  refine h2.trans (sum_le_sum fun i _ => ?_)
  by_cases hbi : b i = true
  · simp only [hF, hW, hbi, ite_true]
    rw [pi_int ρ i (f := fun e => L i + (Real.exp (T i / N) * (L i * (1 + C i / lo i)) + a * N * (1 - on (A i) (fair (A i) (ν i true) (ν i false) (C i)) e (T i)))) ((Nice.const _).add ((Nice.const _).add (((Nice.const 1).sub (on_nice _)).smul _))),
      integral_add (Nice.const _).int ((Nice.const _).add (((Nice.const 1).sub (on_nice _)).smul _)).int, integral_add (Nice.const _).int (((Nice.const 1).sub (on_nice _)).smul _).int]
    simp only [integral_const, probReal_univ, one_smul]
    rw [integral_const_mul, add_assoc]
  · simp only [hF, hW, hbi, Bool.false_eq_true, ite_false, add_zero]
    exact (pi_int ρ i (spend_nice (S := A i) (go := go i) (T := T i) 0)).le

end Many

/-! ### A belief that mixes start times -/

section Start
variable {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} {S : Skill E O B} {best : List O → ℝ} {T : ℕ} {L : ℝ} [MeasurableSingletonClass O]

/-- The believed law `G` of good courses is a mixture over start times: with weight `w m` the skill shows for `m` practices what a dud shows (law `D`), and from then on anything (`Gm m`). -/
structure Mixes (S : Skill E O B) (G D : Measure E) (Gm : ℕ → Measure E) (w : ℕ → ℝ) (T : ℕ) : Prop where
  pos : ∀ m, 0 ≤ w m
  mix : ∀ h, G.real (S.at_ h) = ∑ m ∈ range T, w m * (Gm m).real (S.at_ h)
  silent : ∀ m < T, ∀ h : List O, h.length ≤ m → (Gm m).real (S.at_ h) = D.real (S.at_ h)

/-- The weight of a start after `n` practices or later. -/
def tail (w : ℕ → ℝ) (T n : ℕ) : ℝ := ∑ m ∈ Ico n T, w m

variable {G D P : Measure E} {Gm : ℕ → Measure E} {w : ℕ → ℝ}

/-- **Silence counts by the clock and not by the nats.** Whatever a skill has shown in `n` practices, the evidence against it is at most `1 / tail n`: no law is asked for. -/
theorem silence (hG : Mixes S G D Gm w T) (h : List O) (hn : 0 < tail w T h.length) : fair S G D (1 / tail w T h.length) h := by
  have h1 : tail w T h.length * D.real (S.at_ h) ≤ G.real (S.at_ h) := by
    rw [hG.mix, tail, sum_mul]
    refine le_trans (sum_le_sum fun m hm => ?_) (sum_le_sum_of_subset_of_nonneg (s := Ico h.length T) (fun m hm => mem_range.2 (mem_Ico.1 hm).2) fun m _ _ => mul_nonneg (hG.pos m) measureReal_nonneg)
    rw [hG.silent m (mem_Ico.1 hm).2 h (mem_Ico.1 hm).1]
  rw [fair, one_div, ← div_eq_inv_mul, le_div_iff₀ hn]; linarith

variable [Countable O]

/-- **After the silence the weight is paid once.** If the belief gives the true law `P` of a good skill the weight `w`, the evidence against the skill ever passes `C` with chance at most `1 / (w C)`. -/
theorem seen_late [IsProbabilityMeasure D] [IsProbabilityMeasure P] {w C : ℝ} (hC : 0 ≤ C) (hw : ∀ h, w * P.real (S.at_ h) ≤ G.real (S.at_ h)) : w * C * ∫ e, (1 - on S (fair S G D C) e T) ∂P ≤ 1 := by
  rcases le_or_gt w 0 with h0 | h0
  · have : 0 ≤ ∫ e, (1 - on S (fair S G D C) e T) ∂P := integral_nonneg fun e => sub_nonneg.2 (on_mem e T).2
    exact (mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg h0 hC) this).trans zero_le_one
  refine le_trans (mul_le_mul_of_nonneg_left (integral_mono ((Nice.const 1).sub (on_nice _)).int ((Nice.const 1).sub (on_nice (S := S) (go := fair S P D (w * C)) T)).int fun e => ?_) (by positivity)) (mistaken (S := S) (G := P) (D := D) (C := w * C) (T := T))
  refine sub_le_sub_left (prod_le_prod₀ (fun k _ => by split_ifs <;> norm_num) fun k _ => ?_) 1
  by_cases h1 : fair S P D (w * C) (shown S e k)
  · have h2 : fair S G D C (shown S e k) := by
      have h3 : D.real (S.at_ (shown S e k)) ≤ w * C * P.real (S.at_ (shown S e k)) := h1
      have := mul_le_mul_of_nonneg_left (hw (shown S e k)) hC
      rw [fair]; linarith
    rw [ite_eq_left h1, ite_eq_left h2]
  · rw [ite_eq_right h1]; split_ifs <;> norm_num

variable [Finite O]

lemma shown_nice (φ : List O → ℝ) (n : ℕ) : Nice fun e => φ (shown S e n) := by
  have hf : (Set.range fun e => shown S e n).Finite := by
    induction n with
    | zero => exact (Set.finite_singleton []).subset (by rintro _ ⟨e, rfl⟩; rfl)
    | succ n ih => exact (Set.Finite.image2 (fun o h => o :: h) Set.finite_univ ih).subset (by rintro _ ⟨e, rfl⟩; exact ⟨S.out n e, trivial, _, ⟨e, rfl⟩, rfl⟩)
  obtain ⟨C, hC⟩ := (hf.image fun h => |φ h|).bddAbove
  exact ⟨shown_meas φ n, C, fun e => hC ⟨_, ⟨e, rfl⟩, rfl⟩⟩

/-- The mean of a power of the odds, practice by practice. -/
lemma odds_mean [IsProbabilityMeasure G] [IsProbabilityMeasure D] [IsProbabilityMeasure P] {η : ℝ} {κ : ℕ → ℝ} (hκ : ∀ k, 0 ≤ κ k) (ht : Starts S G D P T η κ) {n : ℕ} (hn : n ≤ T) :
    ∫ e, (D.real (S.at_ (shown S e n)) / G.real (S.at_ (shown S e n))) ^ η ∂P ≤ ∏ k ∈ range n, κ k := by
  set ρ : List O → ℝ := fun h => (D.real (S.at_ h) / G.real (S.at_ h)) ^ η with hρ
  have main : ∀ d (h : List O), h.length + d = n → ∫ e in S.at_ h, ρ (shown S e n) ∂P ≤ (∏ k ∈ Ico h.length n, κ k) * (ρ h * P.real (S.at_ h)) := fun d => by
    induction d with
    | zero =>
      intro h hd
      rw [setIntegral_congr_fun (Skill.at_meas _) (g := fun _ => ρ h) fun e he => by dsimp only; rw [← hd, Nat.add_zero, shown_at he], setIntegral_const, smul_eq_mul, show h.length = n by omega, Ico_self, prod_empty, one_mul, mul_comm]
    | succ d ih =>
      intro h hd
      rcases (measureReal_nonneg (μ := P) (s := S.at_ h)).eq_or_lt with h3 | h3
      · rw [← h3, mul_zero, mul_zero, setIntegral_measure_zero _ ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h3.symm)]
      obtain ⟨hi, hstep⟩ := ht h (by omega) h3
      have h4 : ∫ e in S.at_ h, ρ (shown S e n) ∂P ≤ ∫ e in S.at_ h, (∏ k ∈ Ico (h.length + 1) n, κ k) * ρ (S.out h.length e :: h) ∂P := by
        refine split_two h (shown_nice _ _).int.integrableOn (hi.const_mul _) fun o => ?_
        rw [setIntegral_congr_fun (Skill.at_meas _) (f := fun e => (∏ k ∈ Ico (h.length + 1) n, κ k) * ρ (S.out h.length e :: h)) (g := fun _ => (∏ k ∈ Ico (h.length + 1) n, κ k) * ρ (o :: h)) fun e he => by dsimp only; rw [show S.out h.length e = o from he.2], setIntegral_const, smul_eq_mul, mul_comm (P.real _), mul_assoc]
        exact ih (o :: h) (by rw [List.length_cons]; omega)
      rw [integral_const_mul] at h4
      rw [prod_eq_prod_Ico_succ_bot (by omega : h.length < n)]
      refine h4.trans ((mul_le_mul_of_nonneg_left hstep (prod_nonneg fun k _ => hκ k)).trans (le_of_eq ?_))
      ring
  have h1 := main n [] (by simp)
  have one : ∀ μ : Measure E, IsProbabilityMeasure μ → μ.real (S.at_ []) = 1 := fun μ _ => probReal_univ
  rw [hρ] at h1; dsimp only at h1
  rwa [one P ‹_›, one D ‹_›, one G ‹_›, div_one, Real.one_rpow, mul_one, mul_one, show S.at_ [] = Set.univ from rfl, setIntegral_univ, List.length_nil, ← range_eq_Ico] at h1

lemma sqrt_sum (s : Finset ℕ) (f : ℕ → ℝ) (hf : ∀ m, 0 ≤ f m) : √(∑ m ∈ s, f m) ≤ ∑ m ∈ s, √(f m) := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert m s hm ih =>
    rw [sum_insert hm, sum_insert hm]
    refine le_trans ?_ (add_le_add le_rfl ih)
    exact Real.sqrt_le_iff.2 ⟨by positivity, by nlinarith [Real.sq_sqrt (hf m), Real.sq_sqrt (sum_nonneg fun i _ => hf i : 0 ≤ ∑ m ∈ s, f m), mul_nonneg (Real.sqrt_nonneg (f m)) (Real.sqrt_nonneg (∑ m ∈ s, f m))]⟩

/-- **How long a dud is borne.** The true law of the skill is `P`. Once `tail n` is below `1 / (2 C)`, the evidence is still below `C` after `n` practices only if some start before `n` looks right, and the chance of that is small: a start at `m` counts for the root of its weight, times the factors `κ m k` by which the practices since then speak against it. -/
theorem patience [IsProbabilityMeasure D] [IsProbabilityMeasure P] [∀ m, IsProbabilityMeasure (Gm m)] (hG : Mixes S G D Gm w T) (ho : Open S D P) {κ : ℕ → ℕ → ℝ} (hκ : ∀ m k, 0 ≤ κ m k) (hs : ∀ m < T, Starts S D (Gm m) P T (1 / 2) (κ m))
    {C : ℝ} (hC : 0 < C) {n : ℕ} (hn : n ≤ T) (ht : 2 * C * tail w T n ≤ 1) : P.real {e | fair S G D C (shown S e n)} ≤ √(2 * C) * ∑ m ∈ range n, √(w m) * ∏ k ∈ range n, κ m k := by
  set F : E → ℝ := fun e => √(2 * C) * ∑ m ∈ range n, √(w m) * ((Gm m).real (S.at_ (shown S e n)) / D.real (S.at_ (shown S e n))) ^ (1 / 2 : ℝ) with hF
  have nF : Nice F := (Nice.sum fun m _ => (shown_nice (S := S) (fun h => ((Gm m).real (S.at_ h) / D.real (S.at_ h)) ^ (1 / 2 : ℝ)) n).smul _).smul _
  have hms : MeasurableSet {e | fair S G D C (shown S e n)} := by
    have := shown_meas (S := S) (fun h => if fair S G D C h then (1 : ℝ) else 0) n (measurableSet_singleton 1)
    refine (congrArg MeasurableSet ?_).mp this
    ext e; simp
  -- a history that cannot happen is not seen
  have hP : ∀ᵐ e ∂P, 0 < P.real (S.at_ (shown S e n)) := by
    rw [ae_iff]
    refine measure_mono_null (t := ⋃ h ∈ {h | P (S.at_ h) = 0}, S.at_ h) (fun e he => ?_) ((measure_biUnion_null_iff (Set.to_countable _)).2 fun h hh => hh)
    exact Set.mem_biUnion (x := shown S e n) ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 (le_antisymm (not_lt.1 he) measureReal_nonneg)) (mem_shown S e n).1
  have hF0 : ∀ e, 0 ≤ F e := fun e => mul_nonneg (Real.sqrt_nonneg _) (sum_nonneg fun m _ => mul_nonneg (Real.sqrt_nonneg _) (Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _))
  have h1 : P.real {e | fair S G D C (shown S e n)} ≤ ∫ e, F e ∂P := by
    rw [← integral_indicator_one hms]
    refine integral_mono_ae ((integrable_const (1 : ℝ)).indicator hms) nF.int ?_
    filter_upwards [hP] with e he
    by_cases h2 : fair S G D C (shown S e n)
    swap
    · rw [Set.indicator_of_notMem (by exact h2)]; exact hF0 e
    rw [Set.indicator_of_mem (by exact h2)]
    set h := shown S e n
    have hl : h.length = n := (mem_shown S e n).2
    have hD := ho h he
    set d := D.real (S.at_ h)
    have h3 : d ≤ C * G.real (S.at_ h) := h2
    have h4 : G.real (S.at_ h) = ∑ m ∈ range n, w m * (Gm m).real (S.at_ h) + tail w T n * d := by
      rw [hG.mix, tail, sum_mul, range_eq_Ico, range_eq_Ico, ← sum_Ico_consecutive _ (Nat.zero_le n) hn]
      congr 1
      exact sum_congr rfl fun m hm => by rw [hG.silent m (mem_Ico.1 hm).2 h (by rw [hl]; exact (mem_Ico.1 hm).1)]
    have h5 : 1 ≤ 2 * C * ∑ m ∈ range n, w m * ((Gm m).real (S.at_ h) / d) := by
      have h6 : ∑ m ∈ range n, w m * ((Gm m).real (S.at_ h) / d) = (∑ m ∈ range n, w m * (Gm m).real (S.at_ h)) / d := by rw [Finset.sum_div]; exact sum_congr rfl fun m _ => by ring
      rw [h6, mul_div_assoc', le_div_iff₀ hD]
      rw [h4] at h3
      have := mul_le_mul_of_nonneg_right ht hD.le
      nlinarith
    have h7 : ∀ m, 0 ≤ w m * ((Gm m).real (S.at_ h) / d) := fun m => mul_nonneg (hG.pos m) (div_nonneg measureReal_nonneg measureReal_nonneg)
    have h8 := (Real.sqrt_le_sqrt h5).trans (le_of_eq (Real.sqrt_mul (by positivity) _))
    rw [Real.sqrt_one] at h8
    refine h8.trans (mul_le_mul_of_nonneg_left ((sqrt_sum _ _ h7).trans (le_of_eq (sum_congr rfl fun m _ => ?_))) (Real.sqrt_nonneg _))
    rw [Real.sqrt_mul (hG.pos m), Real.sqrt_eq_rpow (_ / _)]
  refine h1.trans ?_
  rw [hF, integral_const_mul]
  have nI : ∀ m, Nice fun e => √(w m) * ((Gm m).real (S.at_ (shown S e n)) / D.real (S.at_ (shown S e n))) ^ (1 / 2 : ℝ) := fun m => (shown_nice (S := S) (fun h => ((Gm m).real (S.at_ h) / D.real (S.at_ h)) ^ (1 / 2 : ℝ)) n).smul _
  rw [integral_finsetSum _ fun m _ => (nI m).int]
  refine mul_le_mul_of_nonneg_left (sum_le_sum fun m hm => ?_) (Real.sqrt_nonneg _)
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left (odds_mean (hκ m) (hs m ((mem_range.1 hm).trans_le hn)) hn) (Real.sqrt_nonneg _)

/-- What a dud loses, by the chances that it is still borne. -/
lemma borne (hB : 0 ≤ B) [IsProbabilityMeasure P] (C : ℝ) : ∫ e, spend S (fair S G D C) T 0 e ∂P ≤ B * ∑ n ∈ range T, P.real {e | fair S G D C (shown S e n)} := by
  have hms : ∀ n, MeasurableSet {e | fair S G D C (shown S e n)} := fun n => by
    have := shown_meas (S := S) (fun h => if fair S G D C h then (1 : ℝ) else 0) n (measurableSet_singleton 1)
    refine (congrArg MeasurableSet ?_).mp this
    ext e; simp
  have h1 : ∀ n, Integrable ({e | fair S G D C (shown S e n)}.indicator (1 : E → ℝ)) P := fun n => (integrable_const (1 : ℝ)).indicator (hms n)
  calc ∫ e, spend S (fair S G D C) T 0 e ∂P ≤ ∫ e, B * ∑ n ∈ range T, {e | fair S G D C (shown S e n)}.indicator (1 : E → ℝ) e ∂P := by
        refine integral_mono (spend_nice _).int ((integrable_finsetSum _ fun n _ => h1 n).const_mul B) fun e => ?_
        dsimp only
        rw [spend, ← range_eq_Ico, mul_sum]
        refine sum_le_sum fun n _ => mul_le_mul (S.loss_le n e) ?_ (on_mem e _).1 hB
        rw [on, prod_range_succ]
        by_cases h2 : fair S G D C (shown S e n)
        · rw [Set.indicator_of_mem (by exact h2), ite_eq_left h2, mul_one]; exact (on_mem e n).2
        · rw [Set.indicator_of_notMem (by exact h2), ite_eq_right h2, mul_zero]
    _ = _ := by
        rw [integral_const_mul, integral_finsetSum _ fun n _ => h1 n]
        simp only [integral_indicator_one (hms _)]

end Start

section Wait
variable {I O : Type*} [Nonempty O] [Fintype I] [MeasurableSpace O] [MeasurableSingletonClass O] {E : I → Type*} [∀ i, MeasurableSpace (E i)] {B : ℝ} {A : ∀ i, Skill (E i) O B} {best : I → List O → ℝ} {T : I → ℕ} {L : I → ℝ}
  {ν : ∀ i, Bool → Measure (E i)} [hν : ∀ i k, IsProbabilityMeasure (ν i k)]

/-- **How late a start is waited for.** Under a mixture over start times, the rule does not settle for the steady skill while a skill has fewer than `n` practices, whatever it shows, if `exp (T / N) L (1 + 1 / (lo tail n)) < (a - l) N`: about odds times tail times what is saved per episode times the life above what building costs. -/
theorem waits [Countable O] {m : (I → Bool) → ℝ} [IsFiniteMeasure (drawn m ν)] (hB : 0 ≤ B) (hm : ∀ b, 0 ≤ m b) (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s j : I} {a : ℝ} (hs : ∀ h, best s h = a) {lo hi l : ℝ} (hlo : 0 < lo) (ho : Odds m j lo hi) {N : ℕ} (hN : 0 < N) (hl : ∀ᵐ e ∂ν j true, Grain.low (A j) (best j) (T j) e ≤ l)
    {Gm : ℕ → Measure (E j)} {w : ℕ → ℝ} (hG : Mixes (A j) (ν j true) (ν j false) Gm w (T j)) {r : List ((I × Bool) × O) → I × Bool} (hr : Keeps best (news A (drawn m ν) (N / (N + 1)) best) r)
    {H : List ((I × Bool) × O)} (hz : drawn m ν (fit A H) ≠ 0) (hn : 0 < tail w (T j) (own j H).length) (hlong : Real.exp (T j / N) * (L j * (1 + 1 / tail w (T j) (own j H).length / lo)) < (a - l) * N) : (r H).1 ≠ s :=
  held hB hm hS hs hlo ho hN hl hlong hr hz (silence hG _ hn)

/-- **No agent finds late starters for less.** A good skill shows in its first `n i - 1` practices what a dud shows. In the world without a good skill and in each world with one good skill an agent loses at most `R`. Then `R` is `(d - a) ∑ n i / 2` or more, or at least `g N / (2 exp (2 / e))`: it gives every dud half the silence, or it gives up a set part of the life. -/
theorem no_shelter [Finite O] {σ : List ((I × Bool) × O) → I × Bool} (hS : ∀ i, Course (A i) (best i) (T i) (L i)) {s : I} {a d g R : ℝ} (hs : ∀ h, best s h = a) (hs' : ∀ k e, (A s).loss k e = a) (hd : ∀ i ≠ s, ∀ᵐ e ∂ν i false, ∀ k, d ≤ (A i).loss k e) (had : a < d)
    {n : I → ℕ} (hn : ∀ i ≠ s, ∀ᵐ e ∂ν i true, (∀ k < n i, a ≤ (A i).loss k e) ∧ (∀ k < n i, a ≤ best i (shown (A i) e k)) ∧ ∃ k, (A i).loss k e ≤ a - g) (hg : 0 < g)
    (same : ∀ i ≠ s, ∀ h : List O, h.length < n i → (ν i true).real ((A i).at_ h) = (ν i false).real ((A i).at_ h)) {N : ℕ} (hN : 0 < N) (hR : 0 < R) (hlong : R < g * N / (2 * Real.exp (2 * Real.exp (-1))))
    (h0 : behind A best (Measure.pi fun i => ν i false) σ N ≤ R) (h1 : ∀ j ≠ s, behind A best (Measure.pi fun i => ν i (Function.update (fun _ => false) j true i)) σ N ≤ R) :
    (d - a) * ∑ j ∈ univ.erase s, (n j : ℝ) / 2 ≤ R := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  set X := Real.log (g * N / (2 * R)) / 2 - Real.exp (-1) with hX
  have hX0 : 0 < X := by
    have h2 : Real.exp (2 * Real.exp (-1)) < g * N / (2 * R) := by
      rw [lt_div_iff₀ (by positivity)] at hlong ⊢; linarith
    have := (Real.lt_log_iff_exp_lt (by positivity)).2 h2
    rw [hX]; linarith
  have key := no_better (J := fun j => 2 * X / (n j + 1)) hS hs hs' hd had hn hg (fun j => by positivity) (fun i hi h hh hD => ⟨fun o ho => ?_, ?_⟩) hN hR h0 h1
  · refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => le_min le_rfl ?_) (by linarith)) key
    rw [← hX, div_div_eq_mul_div, div_le_div_iff₀ two_pos (by positivity)]
    nlinarith
  · rw [same i hi _ (by rw [List.length_cons]; omega)]; exact ho
  · have h3 : ∀ h : List O, h.length < n i → ev (A i) (ν i true) (ν i false) h = 0 := fun h hl => by
      rw [ev, same i hi h hl]
      rcases eq_or_ne ((ν i false).real ((A i).at_ h)) 0 with h4 | h4
      · rw [h4]; simp
      · rw [div_self h4, Real.log_one]
    simp only [h3 h (by omega), fun e => h3 ((A i).out h.length e :: h) (by rw [List.length_cons]; omega), sub_self, integral_zero]
    positivity

end Wait

/-! ### A case in which everything holds: coins that change after a silence -/

section Coins
variable {n : ℕ}

/-- As `tosses`, with a coin `c i` of its own for each practice. -/
noncomputable def flips (n : ℕ) (k : Bool) (c : ℕ → ℝ) : Measure (Bool × (Fin n → Bool)) := (Measure.dirac k).prod (Measure.pi fun i : Fin n => coin (c i))

/-- The coin `q` in the first `m` practices, then the coin `p`. -/
def after (q p : ℝ) (m k : ℕ) : ℝ := if k < m then q else p

lemma after_mem {q p : ℝ} (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (m k : ℕ) : 0 < after q p m k ∧ after q p m k < 1 := by unfold after; split_ifs; exacts [hq, hp]

variable {c c' : ℕ → ℝ} (hc : ∀ i, 0 < c i ∧ c i < 1)
include hc

lemma flips_prob (k : Bool) : IsProbabilityMeasure (flips n k c) := by
  have := fun i => coin_prob ⟨(hc i).1.le, (hc i).2.le⟩; unfold flips; infer_instance

lemma flips_real (k : Bool) (h : List Bool) (hl : h.length ≤ n) : (flips n k c).real ((tossed n).at_ h) = ∏ i : Fin n, (coin (c i)).real (open_ n h i) := by
  have := fun i => coin_prob ⟨(hc i).1.le, (hc i).2.le⟩
  rw [tossed_at h hl, flips, measureReal_prod_prod, measureReal_def (Measure.pi _), Measure.pi_pi, ENNReal.toReal_prod]
  simp [measureReal_def]

lemma flips_next (k o : Bool) (h : List Bool) (hl : h.length < n) : (flips n k c).real ((tossed n).at_ (o :: h)) = face (c h.length) o * (flips n k c).real ((tossed n).at_ h) := by
  have := fun i => coin_prob ⟨(hc i).1.le, (hc i).2.le⟩
  rw [flips_real hc k _ (by rw [List.length_cons]; omega), flips_real hc k _ hl.le, ← mul_prod_erase univ _ (mem_univ (⟨h.length, hl⟩ : Fin n)), ← mul_prod_erase univ (fun i : Fin n => (coin (c i)).real (open_ n h i)) (mem_univ (⟨h.length, hl⟩ : Fin n)),
    open_univ h _ le_rfl, probReal_univ, one_mul]
  congr 1
  · have h1 := tosses_next (n := n) ⟨(hc h.length).1.le, (hc h.length).2.le⟩ k o h hl
    rw [open_cons, ite_eq_left rfl]
    have h2 := coin_real ⟨(hc h.length).1.le, (hc h.length).2.le⟩
    cases o <;> simp [face, h2]
  · refine prod_congr rfl fun i hi => ?_
    rw [open_cons, ite_eq_right fun h2 => ne_of_mem_erase hi (Fin.ext h2)]

lemma flips_pos (k : Bool) (h : List Bool) (hl : h.length ≤ n) : 0 < (flips n k c).real ((tossed n).at_ h) := by
  induction h with
  | nil => have := flips_prob (n := n) hc k; rw [show (tossed n).at_ [] = Set.univ from rfl, probReal_univ]; norm_num
  | cons o h ih =>
    rw [List.length_cons] at hl
    rw [flips_next hc k o h (by omega)]
    exact mul_pos (face_pos (hc _) o) (ih (by omega))

/-- The practice after the tosses shows the kind. -/
lemma flips_last (k : Bool) (h : List Bool) (hl : n ≤ h.length) : (flips n k c).real ((tossed n).at_ ((!k) :: h)) = 0 := by
  have := flips_prob (n := n) hc k
  have := fun i => coin_prob ⟨(hc i).1.le, (hc i).2.le⟩
  refine (measureReal_eq_zero_iff (measure_ne_top _ _)).2 (measure_mono_null (t := {!k} ×ˢ Set.univ) (fun e he => ?_) ?_)
  · have : (tossed n).out h.length e = !k := he.2
    simp only [tossed, show ¬ h.length < n by omega, dite_false] at this
    exact ⟨this, trivial⟩
  · rw [flips, Measure.prod_prod, Measure.dirac_apply' _ (measurableSet_singleton _)]; cases k <;> simp

lemma flips_kind (k : Bool) : ∀ᵐ e ∂flips n k c, e.1 = k := by
  have := fun i => coin_prob ⟨(hc i).1.le, (hc i).2.le⟩
  exact Measure.quasiMeasurePreserving_fst.ae (p := fun g => g = k) (by rw [ae_dirac_iff (measurableSet_singleton k)])

lemma flips_ac (hc' : ∀ i, 0 < c' i ∧ c' i < 1) (k : Bool) : flips n k c' ≪ flips n k c := by
  have := fun i => coin_prob ⟨(hc i).1.le, (hc i).2.le⟩
  have := fun i => coin_prob ⟨(hc' i).1.le, (hc' i).2.le⟩
  refine Measure.AbsolutelyContinuous.prod Measure.AbsolutelyContinuous.rfl ?_
  refine Measure.AbsolutelyContinuous.mk fun s _ hs => ?_
  suffices s = ∅ by rw [this]; exact measure_empty
  refine Set.eq_empty_of_forall_notMem fun f hf => ?_
  have h1 := measure_mono_null (Set.singleton_subset_iff.2 hf) hs
  rw [← Set.univ_pi_singleton, Measure.pi_pi, prod_eq_zero_iff] at h1
  obtain ⟨i, -, h2⟩ := h1
  have h3 := coin_real ⟨(hc i).1.le, (hc i).2.le⟩
  have h4 : (coin (c i)).real {f i} = face (c i) (f i) := by cases f i <;> simp [face, h3]
  rw [measureReal_def, h2] at h4
  exact (face_pos (hc i) (f i)).ne h4

omit hc

lemma open_ac {E O : Type*} [MeasurableSpace E] [MeasurableSpace O] {B : ℝ} (S : Skill E O B) {Q P : Measure E} [IsFiniteMeasure Q] [IsFiniteMeasure P] (h : P ≪ Q) : Open S Q P := fun h' hP => by
  refine lt_of_le_of_ne measureReal_nonneg fun h2 => hP.ne' ?_
  exact (measureReal_eq_zero_iff (measure_ne_top _ _)).2 (h ((measureReal_eq_zero_iff (measure_ne_top _ _)).1 h2.symm))

/-- Good skills by the belief: silent, that is with the dud's coin `q`, for `m` practices with weight `w m`, then with the coin `p`. -/
noncomputable def starts (n : ℕ) (q p : ℝ) (w : ℕ → ℝ) : Measure (Bool × (Fin n → Bool)) := ∑ m ∈ range (n + 1), ENNReal.ofReal (w m) • flips n true (after q p m)

variable {p q q' : ℝ} (hp : 0 < p ∧ p < 1) (hq : 0 < q ∧ q < 1) (hq' : 0 < q' ∧ q' < 1) {w : ℕ → ℝ} (hw : ∀ m, 0 ≤ w m) (hw1 : ∑ m ∈ range (n + 1), w m = 1)
include hp hq hw

lemma starts_real (s : Set (Bool × (Fin n → Bool))) : (starts n q p w).real s = ∑ m ∈ range (n + 1), w m * (flips n true (after q p m)).real s := by
  have := fun m => flips_prob (n := n) (after_mem hp hq m) true
  rw [starts, measureReal_def, _root_.sum_apply, ENNReal.toReal_sum fun m _ => by rw [_root_.smul_apply, smul_eq_mul]; exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top (measure_ne_top _ _)]
  refine sum_congr rfl fun m _ => ?_
  rw [_root_.smul_apply, smul_eq_mul, ENNReal.toReal_mul, ENNReal.toReal_ofReal (hw m), measureReal_def]

lemma starts_mixes : Mixes (tossed n) (starts n q p w) (flips n false fun _ => q) (fun m => flips n true (after q p m)) w (n + 1) where
  pos := hw
  mix h := starts_real hp hq hw _
  silent m hm h hl := by
    rw [flips_real (after_mem hp hq m) true h (by omega), flips_real (fun _ => hq) false h (by omega)]
    refine prod_congr rfl fun i _ => ?_
    by_cases hi : (i : ℕ) < m
    · rw [after, ite_eq_left hi]
    · have := coin_prob ⟨hp.1.le, hp.2.le⟩
      have := coin_prob ⟨hq.1.le, hq.2.le⟩
      rw [open_univ h i (by omega), after, ite_eq_right hi, probReal_univ, probReal_univ]

include hw1

lemma starts_prob : IsProbabilityMeasure (starts n q p w) := by
  have := fun m => flips_prob (n := n) (after_mem hp hq m) true
  refine ⟨?_⟩
  rw [starts, _root_.sum_apply]
  simp only [_root_.smul_apply, measure_univ, smul_eq_mul, mul_one]
  rw [← ENNReal.ofReal_sum_of_nonneg fun m _ => hw m, hw1, ENNReal.ofReal_one]

omit hw hw1
include hq'

/-- The factor by which a practice of a dud of the coin `q'` speaks against a start that has been. With the right coin, `q' = q`, it is below 1 unless `p = q`. -/
noncomputable def fade (q p q' : ℝ) : ℝ := q' * (p / q) ^ (1 / 2 : ℝ) + (1 - q') * ((1 - p) / (1 - q)) ^ (1 / 2 : ℝ)

lemma fade_nonneg : 0 ≤ fade q p q' := by
  have := sub_pos.2 hp.2; have := sub_pos.2 hq.2; have := sub_pos.2 hq'.2
  have := hp.1; have := hq.1; have := hq'.1
  unfold fade; positivity

lemma flips_starts (m : ℕ) : Starts (tossed n) (flips n false fun _ => q) (flips n true (after q p m)) (flips n false fun _ => q') (n + 1) (1 / 2) fun k => if k < m then 1 else fade q p q' := fun h hl hP => by
  have hm := after_mem hp hq m
  have := flips_prob (n := n) hm true
  have := flips_prob (n := n) (fun _ => hq) false
  have := flips_prob (n := n) (fun _ => hq') false
  refine ⟨(Integrable.of_finite).integrableOn, ?_⟩
  rw [split_bool (μ := flips n false fun _ => q') h fun o => ((flips n true (after q p m)).real ((tossed n).at_ (o :: h)) / (flips n false fun _ => q).real ((tossed n).at_ (o :: h))) ^ (1 / 2 : ℝ)]
  have hf := fade_nonneg hp hq hq'
  by_cases hn : h.length < n
  · set R := (flips n true (after q p m)).real ((tossed n).at_ h) / (flips n false fun _ => q).real ((tossed n).at_ h) with hR
    have hR0 : 0 ≤ R := div_nonneg measureReal_nonneg measureReal_nonneg
    have h1 : ∀ o, ((flips n true (after q p m)).real ((tossed n).at_ (o :: h)) / (flips n false fun _ => q).real ((tossed n).at_ (o :: h))) ^ (1 / 2 : ℝ) = (face (after q p m h.length) o / face q o) ^ (1 / 2 : ℝ) * R ^ (1 / 2 : ℝ) := fun o => by
      rw [flips_next hm true o h hn, flips_next (fun _ => hq) false o h hn, mul_div_mul_comm, Real.mul_rpow (div_nonneg (face_pos (hm _) o).le (face_pos hq o).le) hR0]
    rw [h1, h1, flips_next (fun _ => hq') false _ h hn, flips_next (fun _ => hq') false _ h hn]
    have h2 : (if h.length < m then 1 else fade q p q') = q' * (face (after q p m h.length) true / face q true) ^ (1 / 2 : ℝ) + (1 - q') * (face (after q p m h.length) false / face q false) ^ (1 / 2 : ℝ) := by
      by_cases h3 : h.length < m
      · rw [ite_eq_left h3, after, ite_eq_left h3, div_self (face_pos hq true).ne', div_self (face_pos hq false).ne', Real.one_rpow]; ring
      · rw [ite_eq_right h3, after, ite_eq_right h3, fade]; simp [face]
    dsimp only
    rw [h2]
    simp only [face, ite_true, Bool.false_eq_true, ite_false]
    exact le_of_eq (by ring)
  · have h1 : (flips n false fun _ => q').real ((tossed n).at_ (true :: h)) = 0 := flips_last (fun _ => hq') false h (by omega)
    have h2 : (flips n true (after q p m)).real ((tossed n).at_ (false :: h)) = 0 := flips_last hm true h (by omega)
    rw [h1, h2, zero_div, Real.zero_rpow (by norm_num), zero_mul, mul_zero, add_zero]
    refine mul_nonneg (mul_nonneg (by dsimp only; split_ifs; exacts [zero_le_one, hf]) (Real.rpow_nonneg (div_nonneg measureReal_nonneg measureReal_nonneg) _)) measureReal_nonneg

/-- How long a dud is borne under the weights `w`, up to the odds `C`: in full until twice the tail is below `1 / C`, then by the chance that an earlier start still looks right. -/
noncomputable def bear (w : ℕ → ℝ) (n : ℕ) (f C : ℝ) : ℝ := ∑ k ∈ range (n + 1), if 2 * C * tail w (n + 1) k ≤ 1 then min 1 (√(2 * C) * ∑ m ∈ range k, √(w m) * f ^ (k - m)) else 1

include hw hw1

lemma borne_coins {C : ℝ} (hC : 0 < C) : ∫ e, spend (tossed n) (fair (tossed n) (starts n q p w) (flips n false fun _ => q) C) (n + 1) 0 e ∂(flips n false fun _ => q') ≤ bear w n (fade q p q') C := by
  have := starts_prob hp hq hw hw1
  have := fun m => flips_prob (n := n) (after_mem hp hq m) true
  have := flips_prob (n := n) (fun _ => hq) false
  have := flips_prob (n := n) (fun _ => hq') false
  refine (borne zero_le_one C).trans ?_
  rw [one_mul, bear]
  refine sum_le_sum fun k hk => ?_
  have hk' : k ≤ n + 1 := (mem_range.1 hk).le
  have h1 : (flips n false fun _ => q').real {e | fair (tossed n) (starts n q p w) (flips n false fun _ => q) C (shown (tossed n) e k)} ≤ 1 := measureReal_le_one
  split_ifs with h2
  · refine le_min h1 ((patience (starts_mixes hp hq hw) (open_ac _ (flips_ac (fun _ => hq) (fun _ => hq') false)) (κ := fun m k => if k < m then 1 else fade q p q') (fun m k => by split_ifs; exacts [zero_le_one, fade_nonneg hp hq hq']) (fun m _ => flips_starts hp hq hq' m) hC hk' h2).trans (le_of_eq ?_))
    congr 1
    refine sum_congr rfl fun m hm => ?_
    rw [prod_ite, prod_const_one, one_mul, prod_const]
    congr 2
    rw [show ((range k).filter fun j => ¬ j < m) = Ico m k by ext j; simp [mem_Ico]; omega, Nat.card_Ico]
  · exact h1

omit hw hw1 hq'

variable {K : ℕ} {a : ℝ}

/-- The belief: good skills by `starts`, duds with the coin `q`. -/
noncomputable def kinds (K n : ℕ) (q p : ℝ) (w : ℕ → ℝ) (_ : Option (Fin K)) (k : Bool) : Measure (Bool × (Fin n → Bool)) := if k then starts n q p w else flips n false fun _ => q

/-- The truth: good skills start after `M i` practices, duds toss the coin `q'`. -/
noncomputable def truth (n : ℕ) (q p q' : ℝ) (b : Option (Fin K) → Bool) (M : Option (Fin K) → ℕ) (i : Option (Fin K)) : Measure (Bool × (Fin n → Bool)) := if b i then flips n true (after q p (M i)) else flips n false fun _ => q'

include hw hw1 hq'

/-- **Coins with a late start.** The setting of `coins`, but a good skill tosses the dud's coin `q` in its first `M i` practices and `p` after them. The rule believes in a start after `m` practices with weight `w m`, and takes the duds to toss `q` while they toss `q'`. In every such world it loses at most
`n + 1 + exp ((n + 1) / N) (n + 1) (1 + C (K + 1)) + a N / (w (M i) C)` for a good skill, for any `C`, and `bear` at the level `limit` for a dud. -/
theorem coins_late (ha : 0 ≤ a ∧ a < 1) {N : ℕ} (hN : 0 < N) :
    let A := table K n ⟨ha.1, ha.2.le⟩
    ∃ _ : IsFiniteMeasure (drawn evens (kinds K n q p w)), ∃ r, Keeps (tableBest K n a) (news A (drawn evens (kinds K n q p w)) (N / (N + 1)) (tableBest K n a)) r ∧ ∀ (b : Option (Fin K) → Bool) (M : Option (Fin K) → ℕ) (C : Option (Fin K) → ℝ), (∀ i, M i ≤ n ∧ 0 < w (M i) ∧ 0 < C i) →
      behind A (tableBest K n a) (Measure.pi (truth n q p q' b M)) r N ≤
        ∑ j : Fin K, if b (some j) = true then (n + 1 : ℝ) + Real.exp ((n + 1 : ℕ) / N) * ((n + 1) * (1 + C (some j) * (K + 1))) + a * N / (w (M (some j)) * C (some j)) else bear w n (fade q p q') (limit a 1 N (K + 1)) := by
  intro A
  have p0 := starts_prob hp hq hw hw1
  have p1 := fun m => flips_prob (n := n) (after_mem hp hq m) true
  have p2 := flips_prob (n := n) (fun _ => hq) false
  have p3 := flips_prob (n := n) (fun _ => hq') false
  have hν : ∀ i k, IsProbabilityMeasure (kinds K n q p w i k) := fun i k => by unfold kinds; split_ifs <;> infer_instance
  have hprob : IsProbabilityMeasure (drawn evens (kinds K n q p w)) := evens_prob
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hS := fun i => table_course (K := K) (n := n) ⟨ha.1, ha.2.le⟩ i
  obtain ⟨h0, h1, -⟩ := life_discount hN
  obtain ⟨r, hr⟩ := rule_had (A := A) (best := tableBest K n a) (drawn evens (kinds K n q p w)) h0 h1 zero_le_one fun i => (hS i).mem
  refine ⟨inferInstance, r, hr, fun b M C hM => ?_⟩
  have hρ : ∀ i, IsProbabilityMeasure (truth n q p q' b M i) := fun i => by unfold truth; split_ifs <;> infer_instance
  have hcard : (Fintype.card (Option (Fin K)) : ℝ) = K + 1 := by simp
  have good_low : ∀ e : Bool × (Fin n → Bool), e.1 = true → Grain.low (tossed n) (tossedBest n) (n + 1) e = 0 := fun e he => by
    rw [Grain.low, tossedBest, ite_eq_left ((tossed_late e (n + 1)).2 ⟨by omega, he⟩)]
  have dud_all : ∀ e : Bool × (Fin n → Bool), e.1 = false → ∀ k, (1 : ℝ) ≤ (tossed n).loss k e := fun e he k => by simp [tossed, he]
  have hA : ∀ i, i ≠ none → A i = tossed n ∧ tableBest K n a i = tossedBest n := fun i hi => ⟨ite_eq_right hi, ite_eq_right hi⟩
  have kind : ∀ᵐ e ∂starts n q p w, e.1 = true := by
    rw [ae_iff, starts, _root_.sum_apply]
    refine sum_eq_zero fun m _ => ?_
    rw [_root_.smul_apply, show flips n true (after q p m) {e | ¬ e.1 = true} = 0 from flips_kind (after_mem hp hq m) true, smul_zero]
  have key := told_wrong (A := A) (ν := kinds K n q p w) (ρ := truth n q p q' b M) (s := none) (a := a) (d := 1) (lo := fun _ => 1 / (K + 1)) (hi := fun _ => K + 1) (b := b) (l := fun _ => 0) (C := C) zero_le_one evens_pos hS (fun h => by simp [tableBest]) ha.2
    (fun i hi => ?_) (fun _ => by positivity) (fun i _ => by have := evens_odds i; rwa [hcard] at this) (fun i => ?_) (fun i hi hbi => ?_) (fun i hi hbi => ?_) (fun i => (hM i).2.2.le) hN hr
  · rw [skip_none] at key
    refine key.trans (sum_le_sum fun j _ => ?_)
    obtain ⟨hA1, hA2⟩ := hA (some j) (by simp)
    have hi : (some j : Option (Fin K)) ≠ none := by simp
    by_cases hbj : b (some j) = true
    · simp only [hbj, hi, ite_true, ite_false, hA1]
      have h2 : ∀ h, w (M (some j)) * (truth n q p q' b M (some j)).real ((tossed n).at_ h) ≤ (kinds K n q p w (some j) true).real ((tossed n).at_ h) := fun h => by
        rw [kinds, ite_eq_left rfl, starts_real hp hq hw, truth, ite_eq_left hbj]
        exact single_le_sum (f := fun m => w m * (flips n true (after q p m)).real ((tossed n).at_ h)) (fun m _ => mul_nonneg (hw m) measureReal_nonneg) (mem_range.2 (Nat.lt_succ_of_le (hM (some j)).1))
      have h3 := seen_late (T := n + 1) (D := kinds K n q p w (some j) false) (hM (some j)).2.2.le h2
      have h4 : 0 < w (M (some j)) * C (some j) := mul_pos (hM _).2.1 (hM _).2.2
      rw [mul_comm, ← le_div_iff₀ h4] at h3
      have h5 := mul_le_mul_of_nonneg_left h3 (mul_nonneg ha.1 hN'.le)
      rw [mul_one_div] at h5
      rw [div_div_eq_mul_div, div_one]
      exact add_le_add le_rfl h5
    · simp only [hbj, hi, ite_false, hA1]
      have h2 := borne_coins hp hq hq' hw hw1 (C := limit a 1 N (K + 1)) (zero_lt_one.trans_le (le_max_left _ _))
      simpa only [truth, hbj, kinds, Bool.false_eq_true, ite_true, ite_false] using h2
  · rw [(hA i hi).1]
    exact (flips_kind (fun _ => hq) false).mono dud_all
  · unfold truth
    by_cases hbi : b i = true
    · rw [ite_eq_left hbi, hbi]
      refine open_ac _ ?_
      -- some start has weight, and all starts exclude the same
      refine (flips_ac (after_mem hp hq (M i)) (after_mem hp hq (M i)) true).trans ?_
      refine Measure.AbsolutelyContinuous.mk fun x _ hx => ?_
      rw [kinds, ite_eq_left rfl, starts, _root_.sum_apply, sum_eq_zero_iff] at hx
      have := hx (M i) (mem_range.2 (Nat.lt_succ_of_le (hM i).1))
      rw [_root_.smul_apply, smul_eq_mul, mul_eq_zero] at this
      exact this.resolve_left (by simpa using (hM i).2.1)
    · rw [ite_eq_right hbi, show b i = false by simpa using hbi]
      exact open_ac _ (flips_ac (fun _ => hq) (fun _ => hq') false)
  · rw [(hA i hi).1]
    unfold truth; rw [ite_eq_right (by rw [hbi]; simp)]
    exact (flips_kind (fun _ => hq') false).mono dud_all
  · rw [(hA i hi).1, (hA i hi).2, ite_eq_right hi]
    exact ⟨kind.mono fun e he => (good_low e he).le, Filter.Eventually.of_forall fun e => (Grain.low_mem (tossed_course n) e).1⟩

end Coins

end WrongLaws
end Practice
end Bamdp

#print axioms Bamdp.Practice.WrongLaws.silence
#print axioms Bamdp.Practice.WrongLaws.seen_late
#print axioms Bamdp.Practice.WrongLaws.patience
#print axioms Bamdp.Practice.WrongLaws.waits
#print axioms Bamdp.Practice.WrongLaws.held
#print axioms Bamdp.Practice.WrongLaws.held_by
#print axioms Bamdp.Practice.WrongLaws.lost_for_good
#print axioms Bamdp.Practice.WrongLaws.no_shelter
#print axioms Bamdp.Practice.WrongLaws.told_wrong
#print axioms Bamdp.Practice.WrongLaws.tell_by
#print axioms Bamdp.Practice.WrongLaws.dud_by
#print axioms Bamdp.Practice.WrongLaws.mistaken_by
#print axioms Bamdp.Practice.WrongLaws.starts_mixes
#print axioms Bamdp.Practice.WrongLaws.flips_starts
#print axioms Bamdp.Practice.WrongLaws.coins_late
