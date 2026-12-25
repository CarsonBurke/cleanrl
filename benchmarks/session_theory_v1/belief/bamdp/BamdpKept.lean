import BamdpIncumbent
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic

/-!
# What saved weights are worth, and noise

An earner that makes `a`, and a find that takes `n` practices. How soon can the find come if the agent must never be much worse than never practising (factor `1 + α`)?
* Weights can be put back: after `n` episodes (`BamdpIncumbent`: `practises`, `share_spent`).
* Everything may be lost at any time, so only what is earned counts: after about `n (1 + α) / α`. Rule: `safe_always`, `pace_always`; no agent is faster: `share_spent` at each `t`.
* Practice itself may spoil the earner for good: not before `N / (1 + α)` episodes are gone, and then it is safe (`wait`, both directions).

A find that holds for `ℓ` uses only and cannot be saved: `lost_again`, nobody makes more than `max a (G ℓ / (ℓ + n))` per episode; `again_hits` reaches the second. With saved weights it is `G (N - n)`.

Noise.
* `best_scored`: the best of the saved weights by scores within `ε` is within `2 ε` of the best.
* `estimates_hold`, `noisy_safe`: with sure pay from below and the earner's pay from above, both valid but for chance `δ`, the promise holds in the mean with `δ U` more, `U` what never practising makes.
* `looks_needed`, `looks_count`: telling a coin of chance `q` from one of chance `p` takes at least about `p (1 - p) log (1 / (4 δ)) / (q - p)²` looks.

What it does not say.
* `wait` and `lost_again` are about bare models: first practice and what is left; `n` practices always find again, however often the skill was lost.
* `lost_again` supposes that the loss comes with use. Loss with time alone is not covered.
* That a number of looks of the order of `looks_count` is enough is standard (Hoeffding) and not proved here. The estimates of `estimates_hold` are for an earner that stays as it is.
* The number of looks counts for one skill. Looking at `K` skills or `J` saved copies needs `δ / K` or `δ / J` each.
No claim that anything here is new.
-/

attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Kept
open Incumbent
variable {I O : Type*}

/-! ### Everything may be lost at any time -/

section Always
variable {val : O → ℝ} {w : ℕ → List (I × O) → I → O} {α C a : ℝ} {act : ℕ → State I O → Option I}

/-- Practise only out of what has been earned: nothing that is still to come counts as sure. -/
def Earned (a : ℝ) (val : O → ℝ) (α C : ℝ) (s : State I O) : Prop := s.debt + Incumbent.level (Incumbent.flat a) val s ≤ C + α * s.got

/-- **Safe at every time.** If every practice passes the test, then at every time `t`, so whatever is lost from then on, `a t` is at most `(1 + α)` times what has been made, plus `C`. -/
theorem safe_always (ha : 0 ≤ a) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (hact : ∀ t s i, act t s = some i → Earned a val α C s) (t : ℕ) :
    a * t ≤ (1 + α) * (life (Incumbent.flat a) val w act t).got + C := by
  have h1 : ∀ t, (life (Incumbent.flat a) val w act t).debt ≤ C + α * (life (Incumbent.flat a) val w act t).got := by
    intro t
    induction t with
    | zero => simp [life, hC]
    | succ t ih =>
      rw [life]
      set s := life (Incumbent.flat a) val w act t
      cases hc : act t s with
      | none =>
        obtain ⟨h2, h3⟩ := earn_ge (val := val) (w := w) (Incumbent.flat_fair ha 0) t s
        have h4 := hand_nonneg (val := val) (Incumbent.flat_fair ha 0) s
        rw [h3]; exact ih.trans (add_le_add_right (mul_le_mul_of_nonneg_left (by linarith) hα) C)
      | some i =>
        have h2 : max 0 (Incumbent.level (Incumbent.flat a) val s - val (w t s.seen i)) ≤ Incumbent.level (Incumbent.flat a) val s := max_le (level_nonneg _) (by linarith [hv (w t s.seen i)])
        have h3 := hact t s i hc
        rw [Earned] at h3
        have h4 := mul_le_mul_of_nonneg_left (hv (w t s.seen i)) hα
        simp only [step]; linarith
  have h2 := made_up (val := val) (w := w) (act := act) (Incumbent.flat_fair ha t) t le_rfl
  have h3 := own_le (E := Incumbent.flat a) (val := val) (w := w) (act := act) t
  simp only [Incumbent.flat, Finset.sum_const, Finset.card_range, Nat.card_Ico, nsmul_eq_mul] at h2
  have h4 := h1 t
  simp only [Incumbent.flat] at h4 h3 ⊢
  have h5 := Nat.sub_sub_self (Nat.sub_le t (life (⟨fun _ => a, fun _ => a, fun _ => a⟩ : Earner) val w act t).own)
  rw [h5, Nat.cast_sub h3] at h2
  linarith

/-- **How fast.** An agent that practises whenever the test allows has, as long as nothing has paid, by time `t` made at least `α t / (1 + α) - 1` practices. No agent that is safe at every time makes more than `(α a t + C) / (a (1 + α))` (`share_spent` at `t`).
So a find that takes `n` practices comes after about `n (1 + α) / α` episodes, where with saved weights it comes after `n`. -/
theorem pace_always [Fintype I] (ha : 0 < a) (hα : 0 ≤ α) (hC : 0 ≤ C) (hact : ∀ t s, Earned a val α C s → act t s ≠ none) (h0 : ∀ t H i, val (w t H i) = 0) :
    ∀ t : ℕ, α * t ≤ (1 + α) * ((life (Incumbent.flat a) val w act t).seen.length + 1)
  | 0 => by simp only [life]; simp; linarith
  | t + 1 => by
    have ih := pace_always ha hα hC hact h0 t
    have h1 := null_got (val := val) (w := w) (act := act) ha.le t fun s _ i => Or.inl (h0 s _ i)
    have hd : ∀ t, (life (Incumbent.flat a) val w act t).debt = a * (life (Incumbent.flat a) val w act t).seen.length := by
      intro t; induction t with
      | zero => simp [life]
      | succ t ih =>
        have h2 := (null_got (val := val) (w := w) (act := act) ha.le t fun s _ i => Or.inl (h0 s _ i)).1
        rw [life]; cases act t (life (Incumbent.flat a) val w act t) with
        | none => rw [step]; split_ifs <;> exact ih
        | some i =>
          simp only [Incumbent.flat] at ih h2 ⊢
          simp only [step, Incumbent.level, h2, h0, ih, List.length_cons, sub_zero, max_eq_left ha.le, max_eq_right ha.le]
          push_cast; ring
    have h3 := hd t
    rw [life]
    set s := life (Incumbent.flat a) val w act t
    cases hc : act t s with
    | some i => simp only [step, List.length_cons]; push_cast; linarith
    | none =>
      have h4 : ¬ Earned a val α C s := fun h => hact t s h hc
      rw [Earned, not_le, Incumbent.level, h1.1, h1.2, h3] at h4
      have h5 : (step (Incumbent.flat a) val w t s none).seen = s.seen := by rw [step]; split_ifs <;> rfl
      rw [h5]; simp only [Incumbent.flat, max_eq_left ha.le] at h4; push_cast
      have h6 : a * (α * (t - s.seen.length)) < a * (s.seen.length + 1) := by linarith
      have := lt_of_mul_lt_mul_left h6 ha.le; linarith

end Always

/-! ### Practice itself may lose the earner -/

/-- What an agent has made by time `t` if its first practice (`act s = true`) spoils the earner for good, nothing can be put back and nothing is found. -/
noncomputable def spoilt (a : ℝ) (act : ℕ → Bool) : ℕ → ℝ
  | 0 => 0
  | t + 1 => spoilt a act t + if ∀ s ≤ t, act s = false then a else 0

/-- **Without saved weights practice has to wait.** An agent that is safe over the life in that world too first practises when at least `(a N - C) / (a (1 + α))` episodes are gone, and one that waits so long is safe, whatever practice does. -/
theorem wait {a α C : ℝ} {act : ℕ → Bool} {N T : ℕ} (hT : T < N) (hfirst : act T = true) (hbefore : ∀ s < T, act s = false) :
    a * N ≤ (1 + α) * spoilt a act N + C ↔ a * N - C ≤ a * (1 + α) * T := by
  have h1 : ∀ t ≤ T, spoilt a act t = a * t := by
    intro t; induction t with
    | zero => intro _; simp [spoilt]
    | succ t ih =>
      intro ht
      rw [spoilt, ih (by omega), ite_eq_left fun s hs => hbefore s (by omega)]; push_cast; ring
  have h2 : ∀ n, spoilt a act (T + n) = a * T := by
    intro n; induction n with
    | zero => exact h1 T le_rfl
    | succ n ih =>
      rw [← add_assoc, spoilt, ih, ite_eq_right fun h => by have := h T (by omega); rw [hfirst] at this; exact Bool.noConfusion this, add_zero]
  obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hT.le
  rw [h2 n]; constructor <;> intro h <;> linarith

/-! ### A skill that is lost again -/

/-- Progress to the next find, uses left of the present one, practices, uses that paid, earner's episodes. -/
structure Stock where
  way : ℕ
  left : ℕ
  drill : ℕ
  hit : ℕ
  earn : ℕ

/-- What an agent may do. -/
inductive Move where | earn | use | drill

/-- `n` practices make a find, which holds for `ℓ` uses and cannot be saved. -/
def Stock.next (n ℓ : ℕ) (s : Stock) : Move → Stock
  | .earn => { s with earn := s.earn + 1 }
  | .use => if 0 < s.left then { s with left := s.left - 1, hit := s.hit + 1 } else s
  | .drill => if s.way + 1 = n then { s with way := 0, left := ℓ, drill := s.drill + 1 } else { s with way := s.way + 1, drill := s.drill + 1 }

/-- The course of an agent that chooses by time and state. -/
def stock (n ℓ : ℕ) (act : ℕ → Stock → Move) : ℕ → Stock
  | 0 => ⟨0, 0, 0, 0, 0⟩
  | t + 1 => (stock n ℓ act t).next n ℓ (act t (stock n ℓ act t))

/-- **Lost again, any agent.** Finds that hold for `ℓ` uses and take `n` practices are worth `G ℓ / (ℓ + n)` per episode at best: over `N` episodes nobody makes more than `N` times the larger of that and the earner's pay. With saved weights it is `G (N - n)`. -/
theorem lost_again {n ℓ : ℕ} (hn : 0 < n) {a G : ℝ} (ha : 0 ≤ a) (act : ℕ → Stock → Move) (N : ℕ) :
    G * (stock n ℓ act N).hit + a * (stock n ℓ act N).earn ≤ N * max a (G * ℓ / (ℓ + n)) := by
  have key : ∀ t, (stock n ℓ act t).hit * n + (stock n ℓ act t).left * n + (stock n ℓ act t).way * ℓ ≤ ℓ * (stock n ℓ act t).drill ∧
      (stock n ℓ act t).hit + (stock n ℓ act t).drill + (stock n ℓ act t).earn ≤ t ∧ (stock n ℓ act t).way < n := by
    intro t; induction t with
    | zero => simp [stock, hn]
    | succ t ih =>
      obtain ⟨h1, h2, h3⟩ := ih
      rw [stock]
      set s := stock n ℓ act t
      cases act t s with
      | earn => exact ⟨h1, by simp only [Stock.next]; omega, h3⟩
      | use =>
        simp only [Stock.next]; split_ifs with h
        · refine ⟨?_, by simp only; omega, h3⟩
          simp only; obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero h.ne'
          rw [hm] at h1 ⊢; simp only [Nat.succ_eq_add_one, Nat.add_sub_cancel] at h1 ⊢; linarith
        · exact ⟨h1, by omega, h3⟩
      | drill =>
        simp only [Stock.next]; split_ifs with h
        · refine ⟨?_, by simp only; omega, hn⟩
          simp only
          have h4 : n * ℓ = s.way * ℓ + ℓ := by rw [← h]; ring
          have := Nat.zero_le (s.left * n)
          nlinarith
        · exact ⟨by simp only; nlinarith, by simp only; omega, by simp only; omega⟩
  obtain ⟨h1, h2, -⟩ := key N
  set s := stock n ℓ act N
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hd : (0 : ℝ) < ℓ + n := by positivity
  have h3 : (s.hit : ℝ) * n ≤ ℓ * s.drill := by exact_mod_cast (by have := Nat.zero_le (s.left * n); have := Nat.zero_le (s.way * ℓ); omega : s.hit * n ≤ ℓ * s.drill)
  have h4 : (s.hit : ℝ) + s.drill + s.earn ≤ N := by exact_mod_cast h2
  set m := max a (G * ℓ / (ℓ + n))
  have h5 : G * ℓ ≤ m * (ℓ + n) := (div_le_iff₀ hd).1 (le_max_right _ _)
  have hm : 0 ≤ m := ha.trans (le_max_left _ _)
  have h6 : G * s.hit ≤ m * (s.hit + s.drill) := by
    rcases Nat.eq_zero_or_pos ℓ with h0 | h0
    · have : (s.hit : ℝ) = 0 := by
        rw [h0] at h3; simp only [Nat.cast_zero, zero_mul] at h3
        exact le_antisymm (le_of_mul_le_mul_right (by rw [zero_mul]; exact h3) hn') (Nat.cast_nonneg _)
      rw [this, mul_zero]; positivity
    · have hl : (0 : ℝ) < ℓ := by exact_mod_cast h0
      refine le_of_mul_le_mul_right ?_ hl
      calc G * s.hit * ℓ = s.hit * (G * ℓ) := by ring
        _ ≤ s.hit * (m * (ℓ + n)) := mul_le_mul_of_nonneg_left h5 (Nat.cast_nonneg _)
        _ = m * (s.hit * ℓ + s.hit * n) := by ring
        _ ≤ m * (s.hit * ℓ + ℓ * s.drill) := mul_le_mul_of_nonneg_left (by linarith) hm
        _ = _ := by ring
  have h7 : a * s.earn ≤ m * s.earn := mul_le_mul_of_nonneg_right (le_max_left _ _) (Nat.cast_nonneg _)
  have h8 := mul_le_mul_of_nonneg_left h4 hm
  linarith

/-- Use what is found, else practise. -/
def again (_ : ℕ) (s : Stock) : Move := if 0 < s.left then .use else .drill

/-- And that is reached: `j` rounds of `n + ℓ` episodes bring `j ℓ` uses. -/
theorem again_hits {n : ℕ} (hn : 0 < n) (ℓ : ℕ) : ∀ j, (stock n ℓ again (j * (n + ℓ))).hit = j * ℓ ∧ (stock n ℓ again (j * (n + ℓ))).left = 0 ∧ (stock n ℓ again (j * (n + ℓ))).way = 0
  | 0 => by simp [stock]
  | j + 1 => by
    obtain ⟨h1, h2, h3⟩ := again_hits hn ℓ j
    set T := j * (n + ℓ)
    have hd : ∀ i < n, (stock n ℓ again (T + i)).hit = j * ℓ ∧ (stock n ℓ again (T + i)).left = 0 ∧ (stock n ℓ again (T + i)).way = i := by
      intro i; induction i with
      | zero => intro _; exact ⟨h1, h2, h3⟩
      | succ i ih =>
        intro hi
        obtain ⟨e1, e2, e3⟩ := ih (by omega)
        rw [← add_assoc, stock, again, ite_eq_right (by omega), Stock.next, ite_eq_right (by omega)]
        exact ⟨e1, e2, by simp only; omega⟩
    have hu : ∀ i ≤ ℓ, (stock n ℓ again (T + n + i)).hit = j * ℓ + i ∧ (stock n ℓ again (T + n + i)).left = ℓ - i ∧ (stock n ℓ again (T + n + i)).way = 0 := by
      intro i; induction i with
      | zero =>
        intro _
        obtain ⟨e1, e2, e3⟩ := hd (n - 1) (by omega)
        have : T + n + 0 = T + (n - 1) + 1 := by omega
        rw [this, stock, again, ite_eq_right (by omega), Stock.next, ite_eq_left (by omega)]
        exact ⟨e1, rfl, rfl⟩
      | succ i ih =>
        intro hi
        obtain ⟨e1, e2, e3⟩ := ih (by omega)
        rw [← add_assoc, stock, again, ite_eq_left (by omega), Stock.next, ite_eq_left (by omega)]
        exact ⟨by simp only; omega, by simp only; omega, e3⟩
    obtain ⟨e1, e2, e3⟩ := hu ℓ le_rfl
    have : (j + 1) * (n + ℓ) = T + n + ℓ := by simp only [T]; ring
    rw [this]; exact ⟨by rw [e1]; ring, by omega, e3⟩

/-! ### Noise -/

/-- **Choosing among saved weights by noisy scores.** If every score is within `ε` of the truth, the best-scored one is within `2 ε` of the best. -/
theorem best_scored {J : Type*} {score pay : J → ℝ} {ε : ℝ} (h : ∀ j, |score j - pay j| ≤ ε) {b : J} (hb : ∀ j, score j ≤ score b) (j : J) : pay j - 2 * ε ≤ pay b := by
  have h1 := abs_le.1 (h j); have h2 := abs_le.1 (h b); linarith [hb j]

/-- One life with estimates that hold: `x s` the mean pay of episode `s`, `h t` what the agent takes for sure at time `t`, `l t` what it takes for the most the earner makes. -/
theorem estimates_hold {N : ℕ} {a α C : ℝ} (hα : 0 ≤ α) (hC : 0 ≤ C) {p : ℕ → Prop} {x h l : ℕ → ℝ} (hx : ∀ s, 0 ≤ x s) (hl : ∀ t, a ≤ l t) (hh : ∀ t, h t ≤ a) (hearn : ∀ s, ¬ p s → a ≤ x s)
    (htest : ∀ t < N, p t → (((Finset.range (t + 1)).filter p).card : ℝ) * l t ≤ C + α * (h t * ((N : ℝ) - t - 1))) : a * N ≤ (1 + α) * ∑ s ∈ Finset.range N, x s + C := by
  have h1 : ∀ T, a * (T - ((Finset.range T).filter p).card) ≤ ∑ s ∈ Finset.range T, x s := by
    intro T; induction T with
    | zero => simp
    | succ T ih =>
      rw [Finset.sum_range_succ, Finset.range_add_one, Finset.filter_insert]
      split_ifs with hp
      · rw [Finset.card_insert_of_notMem (by simp)]; push_cast; linarith [hx T]
      · push_cast; linarith [hearn T hp]
  rcases Finset.eq_empty_or_nonempty ((Finset.range N).filter p) with h0 | h0
  · have := h1 N
    have hs : 0 ≤ ∑ s ∈ Finset.range N, x s := Finset.sum_nonneg fun s _ => hx s
    rw [h0, Finset.card_empty, Nat.cast_zero, sub_zero] at this
    have := mul_nonneg hα hs; linarith
  · obtain ⟨t, ht, hmax⟩ := Finset.exists_max_image _ id h0
    rw [Finset.mem_filter, Finset.mem_range] at ht
    have hsame : (Finset.range N).filter p = (Finset.range (t + 1)).filter p := by
      ext s; simp only [Finset.mem_filter, Finset.mem_range]
      exact ⟨fun hs => ⟨Nat.lt_succ_of_le (hmax s (by simpa using hs)), hs.2⟩, fun hs => ⟨by omega, hs.2⟩⟩
    have h2 := htest t ht.1 ht.2
    rw [← hsame] at h2
    -- the episodes after the last practice
    have h3 : a * ((N : ℝ) - t - 1) ≤ ∑ s ∈ Finset.range N, x s := by
      rw [← Finset.sum_range_add_sum_Ico _ (by omega : t + 1 ≤ N)]
      have h4 : ((Finset.Ico (t + 1) N).card : ℝ) * a ≤ ∑ s ∈ Finset.Ico (t + 1) N, x s := by
        rw [← nsmul_eq_mul]; refine Finset.card_nsmul_le_sum _ _ _ fun s hs => hearn s fun hps => ?_
        rw [Finset.mem_Ico] at hs
        have := hmax s (by simp [hs.2, hps]); simp only [id] at this; omega
      rw [Nat.card_Ico, Nat.cast_sub (by omega)] at h4; push_cast at h4
      linarith [Finset.sum_nonneg fun s (_ : s ∈ Finset.range (t + 1)) => hx s]
    have hr : (0 : ℝ) ≤ (N : ℝ) - t - 1 := by have : ((t : ℝ) + 1) ≤ N := by exact_mod_cast ht.1
                                              linarith
    have h5 : α * (h t * ((N : ℝ) - t - 1)) ≤ α * ∑ s ∈ Finset.range N, x s := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_right (hh t) hr).trans h3) hα
    have h6 := mul_le_mul_of_nonneg_left (hl t) (Nat.cast_nonneg (α := ℝ) ((Finset.range N).filter p).card)
    linarith [h1 N]

open MeasureTheory in
/-- **Noise costs its chance.** If the estimates hold except on an event of chance `δ`, and with them the promise, then in the mean never practising (`U`) makes at most `(1 + α)` times what the agent makes, plus `C + δ U`. -/
theorem noisy_safe {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {got : Ω → ℝ} {U α C δ : ℝ} (hU : 0 ≤ U) (hα : 0 ≤ α) (hC : 0 ≤ C) (hg : ∀ ω, 0 ≤ got ω) (hi : Integrable got μ)
    {B : Set Ω} (hB : MeasurableSet B) (hδ : μ.real B ≤ δ) (h : ∀ ω ∉ B, U ≤ (1 + α) * got ω + C) : U ≤ (1 + α) * ∫ ω, got ω ∂μ + C + δ * U := by
  have h1 : ∫ _ω, U ∂μ ≤ ∫ ω, ((1 + α) * got ω + C + B.indicator (fun _ => U) ω) ∂μ := by
    refine integral_mono (integrable_const _) (((hi.const_mul _).add (integrable_const _)).add ((integrable_const _).indicator hB)) fun ω => ?_
    by_cases hω : ω ∈ B
    · simp only [Set.indicator_of_mem hω]; have := mul_nonneg (by linarith : 0 ≤ 1 + α) (hg ω); linarith
    · simp only [Set.indicator_of_notMem hω, add_zero]; exact h ω hω
  have e1 : ∫ ω, ((1 + α) * got ω + C + B.indicator (fun _ => U) ω) ∂μ = ∫ ω, ((1 + α) * got ω + C) ∂μ + ∫ ω, B.indicator (fun _ => U) ω ∂μ := integral_add ((hi.const_mul _).add (integrable_const _)) ((integrable_const _).indicator hB)
  have e2 : ∫ ω, ((1 + α) * got ω + C) ∂μ = ∫ ω, (1 + α) * got ω ∂μ + ∫ _ω, C ∂μ := integral_add (hi.const_mul _) (integrable_const _)
  rw [e1, e2, integral_const_mul, integral_indicator_const _ hB] at h1
  simp only [integral_const, probReal_univ, smul_eq_mul] at h1
  have := mul_le_mul_of_nonneg_right hδ hU; linarith

/-- **How many looks a noisy find takes.** One practice shows an outcome of law `Q` if the skill pays and of law `P` if it does not. Let `A` be the runs of `n` outcomes after which the agent takes the skill up. Then
(chance of `A` under `Q`)² is at most (chance under `P`) times `(∑ Q² / P) ^ n`. For a coin `∑ Q² / P = 1 + (q - p)² / (p (1 - p))`, so taking up half of the good ones and a part `δ` of the bad ones needs about `p (1 - p) log (1 / (4 δ)) / (q - p)²` looks. -/
theorem looks_needed {X : Type*} [Fintype X] {P Q : X → ℝ} (hP : ∀ x, 0 < P x) (n : ℕ) (A : Finset (Fin n → X)) :
    (∑ r ∈ A, ∏ i, Q (r i)) ^ 2 ≤ (∑ r ∈ A, ∏ i, P (r i)) * (∑ x, Q x ^ 2 / P x) ^ n := by
  have hpos : ∀ r : Fin n → X, 0 < ∏ i, P (r i) := fun r => Finset.prod_pos fun i _ => hP _
  have h1 := Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul A (r := fun r => ∏ i, Q (r i)) (f := fun r => ∏ i, P (r i)) (g := fun r => ∏ i, Q (r i) ^ 2 / P (r i)) (fun r _ => (hpos r).le)
    (fun r _ => Finset.prod_nonneg fun i _ => div_nonneg (sq_nonneg _) (hP _).le) (fun r _ => le_of_eq (by
      rw [← Finset.prod_mul_distrib, ← Finset.prod_pow]; exact Finset.prod_congr rfl fun i _ => by rw [mul_div_cancel₀ _ (hP _).ne']))
  refine h1.trans (mul_le_mul_of_nonneg_left ?_ (Finset.sum_nonneg fun r _ => (hpos r).le))
  rw [Fintype.sum_pow]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ A) fun r _ _ => Finset.prod_nonneg fun i _ => div_nonneg (sq_nonneg _) (hP _).le

/-- The coin. -/
theorem coin {p q : ℝ} (h0 : 0 < p) (h1 : p < 1) : q ^ 2 / p + (1 - q) ^ 2 / (1 - p) = 1 + (q - p) ^ 2 / (p * (1 - p)) := by
  have : 1 - p ≠ 0 := by linarith
  field_simp; ring

/-- In looks. -/
theorem looks_count {p q δ : ℝ} (h0 : 0 < p) (h1 : p < 1) (hδ : 0 < δ) {n : ℕ} (A : Finset (Fin n → Bool)) (hP : ∑ r ∈ A, ∏ i, (if r i then p else 1 - p) ≤ δ)
    (hQ : 1 / 2 ≤ ∑ r ∈ A, ∏ i, (if r i then q else 1 - q)) : p * (1 - p) * Real.log (1 / (4 * δ)) ≤ n * (q - p) ^ 2 := by
  have h2 := looks_needed (P := fun b : Bool => if b then p else 1 - p) (Q := fun b : Bool => if b then q else 1 - q) (by intro b; cases b <;> simp <;> linarith) n A
  have h3 : ∑ x : Bool, (if x then q else 1 - q) ^ 2 / (if x then p else 1 - p) = 1 + (q - p) ^ 2 / (p * (1 - p)) := by simp [← coin h0 h1]
  rw [h3] at h2
  have hpp : 0 < p * (1 - p) := mul_pos h0 (by linarith)
  set χ := (q - p) ^ 2 / (p * (1 - p)) with hχ
  have hχ0 : 0 ≤ χ := by positivity
  have h4 : 1 / (4 * δ) ≤ (1 + χ) ^ n := by
    rw [div_le_iff₀ (by positivity)]
    have h5 := h2.trans (mul_le_mul_of_nonneg_right hP (by positivity : 0 ≤ (1 + χ) ^ n))
    have h6 := pow_le_pow_left₀ (by norm_num) hQ 2
    linarith
  have h5 : Real.log (1 / (4 * δ)) ≤ n * χ := by
    calc Real.log (1 / (4 * δ)) ≤ Real.log ((1 + χ) ^ n) := Real.log_le_log (by positivity) h4
      _ = n * Real.log (1 + χ) := Real.log_pow _ _
      _ ≤ n * χ := mul_le_mul_of_nonneg_left (by linarith [Real.log_le_sub_one_of_pos (by linarith : 0 < 1 + χ)]) (Nat.cast_nonneg _)
  calc p * (1 - p) * Real.log (1 / (4 * δ)) ≤ p * (1 - p) * (n * χ) := mul_le_mul_of_nonneg_left h5 hpp.le
    _ = n * (q - p) ^ 2 := by rw [hχ]; field_simp

end Kept
end Practice
end Bamdp

#print axioms Bamdp.Practice.Kept.safe_always
#print axioms Bamdp.Practice.Kept.pace_always
#print axioms Bamdp.Practice.Kept.wait
#print axioms Bamdp.Practice.Kept.lost_again
#print axioms Bamdp.Practice.Kept.again_hits
#print axioms Bamdp.Practice.Kept.best_scored
#print axioms Bamdp.Practice.Kept.estimates_hold
#print axioms Bamdp.Practice.Kept.noisy_safe
#print axioms Bamdp.Practice.Kept.looks_needed
#print axioms Bamdp.Practice.Kept.coin
#print axioms Bamdp.Practice.Kept.looks_count
