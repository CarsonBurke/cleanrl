import BamdpLoops
import BamdpRate
import Mathlib.Analysis.Matrix.Order

/-!
# Trips and features: one life of cut episodes, charged for what it learns

`BamdpLoops.one_life` charges a whole way back for every new act and counts acts by a covering. Here a life is `E` trips of `T` acts, each begun afresh, and new is what a memory of features can't tell. The learner is the same: at every act it does what may be best for all that its record leaves possible, for the acts left of the trip. Pay per act is in `[0, H]`.

**Trips.**
* `trips`: a trip is charged `T H` once, whatever number of new acts it meets, and only if it meets one: at most `T H M + E (m₀ H + T δ)` in all. `M` is the most acts there can be that are promising at the start, each new to those before. No way back is needed, and not `even` either: the cut is the way back.
* `trips_all`: the same for a learner that writes every act, between trips. It is the one to use: a memory that holds new acts alone fits badly.
* `trips_even`: if no state is worth more than `D H` above another with equally many acts left, in truth and in hope, a trip with `k` new acts costs at most `min T ((2 D + 1) k) H`, and the `k` add up to at most `M`. (`review/loops` has this step for one life without cuts.)

**Features.** `M` for three memories:
* a covering of the promising acts, as before;
* `dims`, `linear_life` (its learner may see the world; use `linear_life_fair` in `review/trips`): pay and outcome linear in features, records exact. `M` is the number of dimensions that the **promising** acts add to the record. Nothing about the learner's hope is assumed there. `settled` says why a record speaks for all it spans.
* `ellipsoid_dims`, `few_directions`: a memory with weight `lam` for which new means a squared width above `u`. Then `M log (1 + u) ≤ p log (1 + M L / (p lam)) + M τ / lam`, `p` the number of directions in which promising acts are large (`L`), `τ` what they have outside them. The life's length is not in it, nor the number of all features.
* `misfit`: at an act that isn't new such a memory errs at most by `√(u (lam |θ|² + ∑ ξ²))`, `ξ` what the recorded acts have beyond the linear law. This goes into `δ`.

**What any learner must pay.** `must_pay`: there are `d` worlds with `d` features between them in which every rule has `(d - 1) / 2` trips without pay in the mean. For a rule that does not draw the worst world costs `d - 1` trips against the `d` of `linear_life_fair` (`review/trips`).

**Pay that hope doesn't show.** Something outside hope is found with chance `P` by a trip that goes outside, which costs `C`; while it isn't found each trip lacks `D`.
* `outside_share`: going outside with chance `η` a trip, for ever, loses at most `E η C + D / (η P)`.
* `price`: any rule that would spend `C ∑ v` on it in vain has found it with chance at most `P ∑ v`. So half a chance costs `C / (2 P)`, whatever the rule.

What it does not say.
* The features are given. Learning them is not counted, and where they are wrong the error is in `δ`, every act of the life.
* `δ` for the ellipsoid is assumed: `misfit` bounds the error in one linear reading; what an error in the outcome does to hope needs a slope of hope.
* Hope must hold the truth. `trips` says nothing of pay outside it, `outside_share` does, and only in the mean.
* Only new acts are written in `trips` and `trips_even`, not in `trips_all`. Trips may begin anywhere, but the starts are given.
* `even` in hope is assumed. It holds with a way back in `D` acts (`review/loops`, `even_of_back`).
* The worlds of `must_pay` are chosen against the learner; rules that draw are not in it (their mean over draws obeys the same). A real body can be kinder.
* The best plan under hope is taken as given.
* Not new: elliptical potential, eluder dimension (Russo, Van Roy), episodes with linear features (Jin and others), a floor of exploring.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace Trips
open Loops

/-! ### Trips, not acts -/

section Trips
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- What a record is, and which acts are new to it. More record, less new. -/
structure News (E : Type*) where
  new : List E → E → Prop
  less : ∀ {K K' : List E}, K.Sublist K' → ∀ {e}, new K' e → new K e

/-- Each act of `l`, the last first, was new to `K` and those before it. -/
def Fresh {E : Type*} (W : News E) (K : List E) : List E → Prop
  | [] => True
  | e :: l => W.new (l ++ K) e ∧ Fresh W K l

variable (W : News (S × A)) (pick : List (S × A) → ℕ → S → A)

open Classical in
/-- The record after act `e`. -/
noncomputable def add (K : List (S × A)) (e : S × A) : List (S × A) := if W.new K e then e :: K else K

/-- What a trip of `n` acts pays that starts at `s` with record `K`. -/
noncomputable def pay (f : S → A → S) (r : S → A → ℝ) : ℕ → List (S × A) → S → ℝ
  | 0, _, _ => 0
  | n + 1, K, s => r s (pick K n s) + pay f r n (add W K (s, pick K n s)) (f s (pick K n s))

/-- The record after it. -/
noncomputable def after (f : S → A → S) : ℕ → List (S × A) → S → List (S × A)
  | 0, K, _ => K
  | n + 1, K, s => after f n (add W K (s, pick K n s)) (f s (pick K n s))

open Classical in
/-- The first new act of a trip, if `m₀` acts or more follow it. -/
noncomputable def first (f : S → A → S) (m₀ : ℕ) : ℕ → List (S × A) → S → Option (S × A)
  | 0, _, _ => none
  | n + 1, K, s => if W.new K (s, pick K n s) then (if m₀ ≤ n then some (s, pick K n s) else none) else first f m₀ n K (f s (pick K n s))

lemma add_ge (K : List (S × A)) (e : S × A) : K.Sublist (add W K e) := by
  rw [add]; split_ifs
  · exact List.sublist_cons_self _ _
  · exact List.Sublist.refl _

lemma after_ge : ∀ (n : ℕ) (K : List (S × A)) (s : S), K.Sublist (after W pick f n K s)
  | 0, _, _ => List.Sublist.refl _
  | n + 1, K, s => (add_ge W K _).trans (after_ge n _ _)

lemma pay_nonneg (h : ∀ s a, 0 ≤ r s a) : ∀ (n : ℕ) (K : List (S × A)) (s : S), 0 ≤ pay W pick f r n K s
  | 0, _, _ => le_rfl
  | n + 1, _, _ => add_nonneg (h _ _) (pay_nonneg h n _ _)

variable {W pick} {c : List (S × A) → Claim f r H} {δ : ℝ}

/-- A trip with nothing new before its last `m₀` acts pays what was hoped of it. -/
lemma quiet (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ : ℕ) (K : List (S × A)) : ∀ (n : ℕ) (s : S), first W pick f m₀ n K s = none →
      hope (c K) n s ≤ pay W pick f r n K s + m₀ * H + n * δ
  | 0, s, _ => by
    have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
    simp only [hope, pay, Nat.cast_zero, zero_mul, zero_add, add_zero]; positivity
  | n + 1, s, hn => by
    have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
    rw [first] at hn
    by_cases hk : W.new K (s, pick K n s)
    · rw [ite_eq_left hk] at hn
      have h1 : ¬ m₀ ≤ n := fun h' => by rw [ite_eq_left h'] at hn; exact Option.some_ne_none _ hn
      have h2 := hope_le (c K) hH (n + 1) s
      have h3 := pay_nonneg W pick (f := f) (fun s a => (h s a).1) (n + 1) K s
      have h4 : ((n + 1 : ℕ) : ℝ) * H ≤ m₀ * H := by gcongr; omega
      have h5 : 0 ≤ ((n + 1 : ℕ) : ℝ) * δ := by positivity
      linarith
    · rw [ite_eq_right hk] at hn
      have h1 := quiet h hpick hc hδ m₀ K n _ hn
      have h2 := hc K n s _ hk
      rw [← hpick] at h2
      have h3 : add W K (s, pick K n s) = K := ite_eq_right hk
      rw [pay, h3]; push_cast; linarith

/-- The first new act of a trip is on a plan that in hope is as good as the best there is. -/
lemma found (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s)) (m₀ : ℕ) (K : List (S × A)) {e : S × A} : ∀ (n : ℕ) (s : S), first W pick f m₀ n K s = some e →
    W.new K e ∧ e ∈ Promising (c K) m₀ n ∧ (e :: K).Sublist (after W pick f n K s)
  | 0, s, h => by simp [first] at h
  | n + 1, s, h => by
    rw [first] at h
    by_cases hk : W.new K (s, pick K n s)
    · rw [ite_eq_left hk] at h
      split_ifs at h with h1
      obtain rfl := Option.some.inj h
      refine ⟨hk, ⟨n, h1, Nat.lt_succ_self n, ?_⟩, ?_⟩
      · change _ ≤ by_ (c K) n s (pick K n s); rw [← hpick]; exact best_le_hope _ _ _
      · have h3 : add W K (s, pick K n s) = (s, pick K n s) :: K := ite_eq_left hk
        rw [after, h3]; exact after_ge W pick n _ _
    · rw [ite_eq_right hk] at h
      obtain ⟨a1, ⟨m, b1, b2, b3⟩, a3⟩ := found hpick m₀ K n _ h
      have h3 : add W K (s, pick K n s) = K := ite_eq_right hk
      exact ⟨a1, ⟨m, b1, b2.trans (Nat.lt_succ_self n), b3⟩, by rw [after, h3]; exact a3⟩

/-- The record before trip `j`. Trip `j` starts at `s₀ j`. -/
noncomputable def rec_ (W : News (S × A)) (pick : List (S × A) → ℕ → S → A) (f : S → A → S) (T : ℕ) (s₀ : ℕ → S) (K : List (S × A)) : ℕ → List (S × A)
  | 0 => K
  | j + 1 => after W pick f T (rec_ W pick f T s₀ K j) (s₀ j)

/-- **A trip is charged once, whatever number of new acts it meets, and only if it meets one.** Trips of `T` acts, each begun afresh. The learner does what may be best for all that its record leaves possible, and at an act that is not new its hope is right up to `δ`. `M` is the most acts there can be, all promising at the start, each new to those before. Then `E` trips lose at most `T H M + E (m₀ H + T δ)` against the best that knows the world. Nothing need be undone within a trip. -/
theorem trips (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ T M : ℕ) (K : List (S × A)) (s₀ : ℕ → S)
    (hM : ∀ l : List (S × A), (∀ e ∈ l, e ∈ Promising (c K) m₀ T) → Fresh W K l → l.length ≤ M) (E : ℕ) :
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay W pick f r T (rec_ W pick f T s₀ K j) (s₀ j)) ≤ T * H * M + E * (m₀ * H + T * δ) := by
  have hH : 0 ≤ H := (h (s₀ 0) (Classical.arbitrary A)).1.trans (h (s₀ 0) _).2
  have hope_less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ n s, hope (c K') n s ≤ hope (c K) n s := fun {K K'} hK n => by
    induction n with
    | zero => exact fun _ => le_rfl
    | succ n ih => exact fun s => Finset.sup'_le _ _ fun a _ => (add_le_add (less hK s a).1 (Finset.sup'_le _ _ fun y hy => (ih y).trans (Finset.le_sup' (hope (c K) n) ((less hK s a).2 hy)))).trans (by_le (c K) n s a)
  have main : ∃ l : List (S × A), (∀ e ∈ l, e ∈ Promising (c K) m₀ T) ∧ Fresh W K l ∧ (l ++ K).Sublist (rec_ W pick f T s₀ K E) ∧
      ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay W pick f r T (rec_ W pick f T s₀ K j) (s₀ j)) ≤ T * H * l.length + E * (m₀ * H + T * δ) := by
    induction E with
    | zero => exact ⟨[], by simp, trivial, List.Sublist.refl _, by simp⟩
    | succ E ih =>
      obtain ⟨l, h1, h2, h3, h4⟩ := ih
      set R := rec_ W pick f T s₀ K E with hR
      have hb := best_le_hope (c R) T (s₀ E)
      rw [Finset.sum_range_succ]
      rcases hf : first W pick f m₀ T R (s₀ E) with _ | e
      · refine ⟨l, h1, h2, h3.trans (after_ge W pick T _ _), ?_⟩
        have := quiet h hpick hc hδ m₀ R T (s₀ E) hf
        push_cast; linarith
      · obtain ⟨a1, ⟨m, b1, b2, b3⟩, a3⟩ := found hpick m₀ R T (s₀ E) hf
        refine ⟨e :: l, fun x hx => ?_, ⟨W.less h3 a1, h2⟩, (h3.cons_cons e).trans a3, ?_⟩
        · rcases List.mem_cons.1 hx with rfl | hx
          · have hs := (List.sublist_append_right l K).trans h3
            exact ⟨m, b1, b2, b3.trans (add_le_add (less hs _ _).1 (Finset.sup'_le _ _ fun y hy => (hope_less hs m y).trans (Finset.le_sup' (hope (c K) m) ((less hs _ _).2 hy))))⟩
          · exact h1 x hx
        · have g1 : best f r T (s₀ E) ≤ T * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH T _
          have g2 := pay_nonneg W pick (f := f) (fun s a => (h s a).1) T R (s₀ E)
          have g3 : 0 ≤ m₀ * H + T * δ := by positivity
          rw [List.length_cons]; push_cast; linarith
  obtain ⟨l, h1, h2, -, h4⟩ := main
  have h5 : (l.length : ℝ) ≤ M := by exact_mod_cast hM l h1 h2
  have h6 : T * H * l.length ≤ T * H * M := by gcongr
  linarith

lemma hope_less (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a) {K K' : List (S × A)} (hK : K.Sublist K') : ∀ (n : ℕ) (s : S), hope (c K') n s ≤ hope (c K) n s
  | 0, _ => le_rfl
  | n + 1, s => Finset.sup'_le _ _ fun a _ => (add_le_add (less hK s a).1 (Finset.sup'_le _ _ fun y hy => (hope_less less hK n y).trans (Finset.le_sup' (hope (c K) n) ((less hK s a).2 hy)))).trans (by_le (c K) n s a)

lemma promising_less (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a) {K K' : List (S × A)} (hK : K.Sublist K') {m₀ N N' : ℕ} (hN : N ≤ N') {e : S × A} (he : e ∈ Promising (c K') m₀ N) : e ∈ Promising (c K) m₀ N' := by
  obtain ⟨m, b1, b2, b3⟩ := he
  exact ⟨m, b1, b2.trans_le hN, b3.trans (add_le_add (less hK _ _).1 (Finset.sup'_le _ _ fun y hy => (hope_less less hK m y).trans (Finset.le_sup' (hope (c K) m) ((less hK _ _).2 hy))))⟩

lemma fresh_less {E : Type*} {W : News E} {K K' : List E} (hK : K.Sublist K') : ∀ l : List E, Fresh W K' l → Fresh W K l
  | [], _ => trivial
  | _ :: l, ⟨h1, h2⟩ => ⟨W.less ((List.Sublist.refl l).append hK) h1, fresh_less hK l h2⟩

lemma fresh_append {E : Type*} {W : News E} {K l₂ : List E} (h : Fresh W K l₂) : ∀ l₁ : List E, Fresh W (l₂ ++ K) l₁ → Fresh W K (l₁ ++ l₂)
  | [], _ => h
  | _ :: l, ⟨h1, h2⟩ => ⟨by have e := List.append_assoc l l₂ K; change W.new ((l ++ l₂) ++ K) _; rwa [e], fresh_append h l h2⟩

/-- Up to the first new act the hope is paid out. -/
lemma stretch (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (m₀ : ℕ) (K : List (S × A)) {e : S × A} : ∀ (n : ℕ) (s : S), first W pick f m₀ n K s = some e →
    ∃ m T : ℕ, n = m + 1 + T ∧ e.2 = pick K m e.1 ∧ after W pick f n K s = after W pick f m (e :: K) (f e.1 e.2) ∧
      hope (c K) n s - hope (c K) (m + 1) e.1 + r e.1 e.2 + pay W pick f r m (e :: K) (f e.1 e.2) ≤ pay W pick f r n K s + T * δ
  | 0, s, h => by simp [first] at h
  | n + 1, s, h => by
    rw [first] at h
    by_cases hk : W.new K (s, pick K n s)
    · rw [ite_eq_left hk] at h
      split_ifs at h with h1
      obtain rfl := Option.some.inj h
      have h3 : add W K (s, pick K n s) = (s, pick K n s) :: K := ite_eq_left hk
      exact ⟨n, 0, rfl, rfl, by rw [after, h3], by rw [pay, h3]; simp⟩
    · rw [ite_eq_right hk] at h
      have h3 : add W K (s, pick K n s) = K := ite_eq_right hk
      obtain ⟨m, T, a1, a2, a3, a4⟩ := stretch hpick hc m₀ K n _ h
      have h2 := hc K n s _ hk
      rw [← hpick] at h2
      exact ⟨m, T + 1, by omega, a2, by rw [after, h3, a3], by rw [pay, h3]; push_cast; linarith⟩

/-- `one_try` where all states are worth much the same (by the reader of `BamdpLoops`, `review/loops`, `one_try_even`). -/
lemma one_try_even (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℝ} (even : ∀ n x y, best f r n x ≤ best f r n y + D * H) (evenc : ∀ n x y, hope c n x ≤ hope c n y + D * H) (T m : ℕ) (s s' s'' : S) :
    best f r (m + 1 + T) s - best f r m s'' ≤ hope c (m + 1 + T) s - hope c (m + 1) s' + (2 * D + 1) * H := by
  have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
  have split : ∀ (k n : ℕ) (x : S), best f r (n + k) x ≤ best f r k x + best f r n s'' + D * H := fun k n => by
    induction k with
    | zero => intro x; simpa [best] using even n x s''
    | succ k ih =>
      intro x
      refine Finset.sup'_le _ _ fun a _ => ?_
      change r x a + best f r (n + k) (f x a) ≤ _
      linarith [ih (f x a), best_act (f := f) (r := r) k x a]
  have live : ∀ (k : ℕ) (x : S), best f r k x + hope c (m + 1) s' ≤ hope c (m + 1 + k) x + D * H := fun k => by
    induction k with
    | zero => intro x; simpa [best] using evenc (m + 1) s' x
    | succ k ih =>
      intro x
      obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) fun a => r x a + best f r k (f x a)
      rw [best, ha, ← add_assoc]
      linarith [ih (f x a), act_le c (m + 1 + k) x a]
  have h1 := split (T + 1) m s
  have h2 : best f r (T + 1) s ≤ best f r T s + H := by
    rw [best_eq (fun s a => (h s a).2), best_eq (fun s a => (h s a).2)]; exact hope_more _ hH T s
  rw [show m + (T + 1) = m + 1 + T by omega] at h1
  linarith [live T s]

/-- One trip: `(2 D + 1) H` for each new act that `m₀` or more follow. -/
lemma one_trip (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) {D : ℝ} (even : ∀ n x y, best f r n x ≤ best f r n y + D * H) (evenc : ∀ K n x y, hope (c K) n x ≤ hope (c K) n y + D * H) (m₀ n : ℕ) : ∀ (K : List (S × A)) (s : S),
    ∃ l : List (S × A), (∀ e ∈ l, e ∈ Promising (c K) m₀ n) ∧ Fresh W K l ∧ (l ++ K).Sublist (after W pick f n K s) ∧ best f r n s - pay W pick f r n K s ≤ (2 * D + 1) * H * l.length + (m₀ * H + n * δ) := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro K s
    rcases hf : first W pick f m₀ n K s with _ | e
    · refine ⟨[], by simp, trivial, after_ge W pick n _ _, ?_⟩
      have h1 := quiet h hpick hc hδ m₀ K n s hf
      have h2 := best_le_hope (c K) n s
      simp only [List.length_nil, Nat.cast_zero, mul_zero]; linarith
    · obtain ⟨a1, a2, -⟩ := found hpick m₀ K n s hf
      obtain ⟨m, T, rfl, b2, b3, b4⟩ := stretch hpick hc m₀ K n s hf
      obtain ⟨l, c1, c2, c3, c4⟩ := ih m (by omega) (e :: K) (f e.1 e.2)
      refine ⟨l ++ [e], fun x hx => ?_, fresh_append (l₂ := [e]) (show Fresh W K [e] from ⟨a1, trivial⟩) l c2, by rw [b3, List.append_assoc]; exact c3, ?_⟩
      · rcases List.mem_append.1 hx with hx | hx
        · exact promising_less less (List.sublist_cons_self _ _) (by omega) (c1 x hx)
        · rwa [List.mem_singleton.1 hx]
      · have h4 := one_try_even (c K) h even (evenc K) T m s e.1 (f e.1 e.2)
        have h5 := (h e.1 e.2).1
        rw [List.length_append, List.length_singleton]; push_cast; linarith

/-- **Each trip is charged for its new acts or as a whole, whichever is less.** As `trips`, where moreover no state is worth more than `D H` above another with equally many acts left, in truth and in hope. A trip that meets `k` promising new acts costs at most `min T ((2 D + 1) k) · H`, and all these `k` together are at most `M`. -/
theorem trips_even (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) {D : ℝ} (even : ∀ n x y, best f r n x ≤ best f r n y + D * H) (evenc : ∀ K n x y, hope (c K) n x ≤ hope (c K) n y + D * H) (m₀ T M : ℕ) (K : List (S × A)) (s₀ : ℕ → S)
    (hM : ∀ l : List (S × A), (∀ e ∈ l, e ∈ Promising (c K) m₀ T) → Fresh W K l → l.length ≤ M) (E : ℕ) :
    ∃ k : ℕ → ℕ, ∑ j ∈ Finset.range E, k j ≤ M ∧
      ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay W pick f r T (rec_ W pick f T s₀ K j) (s₀ j)) ≤ ∑ j ∈ Finset.range E, min (T : ℝ) ((2 * D + 1) * k j) * H + E * (m₀ * H + T * δ) := by
  have hH : 0 ≤ H := (h (s₀ 0) (Classical.arbitrary A)).1.trans (h (s₀ 0) _).2
  have one := fun j => one_trip h hpick less hc hδ even evenc m₀ T (rec_ W pick f T s₀ K j) (s₀ j)
  choose l h1 h2 h3 h4 using one
  have all : ∀ E : ℕ, ∃ L : List (S × A), (∀ e ∈ L, e ∈ Promising (c K) m₀ T) ∧ Fresh W K L ∧ (L ++ K).Sublist (rec_ W pick f T s₀ K E) ∧ L.length = ∑ j ∈ Finset.range E, (l j).length := fun E => by
    induction E with
    | zero => exact ⟨[], by simp, trivial, List.Sublist.refl _, by simp⟩
    | succ E ih =>
      obtain ⟨L, a1, a2, a3, a4⟩ := ih
      refine ⟨l E ++ L, fun e he => ?_, fresh_append a2 _ (fresh_less a3 _ (h2 E)), ?_, by rw [List.length_append, a4, Finset.sum_range_succ, add_comm]⟩
      · rcases List.mem_append.1 he with he | he
        · exact promising_less less ((List.sublist_append_right L K).trans a3) le_rfl (h1 E e he)
        · exact a1 e he
      · rw [List.append_assoc]; exact ((List.Sublist.refl _).append a3).trans (h3 E)
  obtain ⟨L, a1, a2, -, a4⟩ := all E
  refine ⟨fun j => (l j).length, a4 ▸ hM L a1 a2, ?_⟩
  have h5 : (E : ℝ) * (m₀ * H + T * δ) = ∑ j ∈ Finset.range E, ((m₀ : ℝ) * H + T * δ) := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  rw [h5, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  have g1 : best f r T (s₀ j) ≤ T * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH T _
  have g2 := pay_nonneg W pick (f := f) (fun s a => (h s a).1) T (rec_ W pick f T s₀ K j) (s₀ j)
  have g3 : 0 ≤ (m₀ : ℝ) * H + T * δ := by positivity
  rcases min_choice (T : ℝ) ((2 * D + 1) * (l j).length) with h' | h' <;> rw [h']
  · linarith
  · linarith [h4 j]

/-- What a trip pays if the record is left as it is till the trip is over. -/
noncomputable def still (pick : List (S × A) → ℕ → S → A) (f : S → A → S) (r : S → A → ℝ) (K : List (S × A)) : ℕ → S → ℝ
  | 0, _ => 0
  | n + 1, s => r s (pick K n s) + still pick f r K n (f s (pick K n s))

lemma still_nonneg (h : ∀ s a, 0 ≤ r s a) (K : List (S × A)) : ∀ (n : ℕ) (s : S), 0 ≤ still pick f r K n s
  | 0, _ => le_rfl
  | n + 1, _ => add_nonneg (h _ _) (still_nonneg h K n _)

/-- **The same for a learner that writes everything**, and does it between trips. `R j` is the record before trip `j`; all that is asked is that it keeps what it had and takes in the first new act of each trip, so it may hold every act that was lived. -/
theorem trips_all (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ {K K' : List (S × A)}, K.Sublist K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, ¬ W.new K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ T M : ℕ) (s₀ : ℕ → S) (R : ℕ → List (S × A))
    (keep : ∀ j, (R j).Sublist (R (j + 1))) (take : ∀ j e, first W pick f m₀ T (R j) (s₀ j) = some e → (e :: R j).Sublist (R (j + 1)))
    (hM : ∀ l : List (S × A), (∀ e ∈ l, e ∈ Promising (c (R 0)) m₀ T) → Fresh W (R 0) l → l.length ≤ M) (E : ℕ) :
    ∑ j ∈ Finset.range E, (best f r T (s₀ j) - still pick f r (R j) T (s₀ j)) ≤ T * H * M + E * (m₀ * H + T * δ) := by
  have hH : 0 ≤ H := (h (s₀ 0) (Classical.arbitrary A)).1.trans (h (s₀ 0) _).2
  have calm : ∀ (K : List (S × A)) (n : ℕ) (s : S), first W pick f m₀ n K s = none → hope (c K) n s ≤ still pick f r K n s + m₀ * H + n * δ := fun K n => by
    induction n with
    | zero => intro s _; simp only [hope, still, Nat.cast_zero, zero_mul, zero_add, add_zero]; positivity
    | succ n ih =>
      intro s hn
      rw [first] at hn
      by_cases hk : W.new K (s, pick K n s)
      · rw [ite_eq_left hk] at hn
        have h1 : ¬ m₀ ≤ n := fun h' => by rw [ite_eq_left h'] at hn; exact Option.some_ne_none _ hn
        have h2 := hope_le (c K) hH (n + 1) s
        have h3 := still_nonneg (pick := pick) (f := f) (fun s a => (h s a).1) K (n + 1) s
        have h4 : ((n + 1 : ℕ) : ℝ) * H ≤ m₀ * H := by gcongr; omega
        have h5 : 0 ≤ ((n + 1 : ℕ) : ℝ) * δ := by positivity
        linarith
      · rw [ite_eq_right hk] at hn
        have h1 := ih _ hn
        have h2 := hc K n s _ hk
        rw [← hpick] at h2
        rw [still]; push_cast; linarith
  have main : ∃ l : List (S × A), (∀ e ∈ l, e ∈ Promising (c (R 0)) m₀ T) ∧ Fresh W (R 0) l ∧ (l ++ R 0).Sublist (R E) ∧
      ∑ j ∈ Finset.range E, (best f r T (s₀ j) - still pick f r (R j) T (s₀ j)) ≤ T * H * l.length + E * (m₀ * H + T * δ) := by
    induction E with
    | zero => exact ⟨[], by simp, trivial, List.Sublist.refl _, by simp⟩
    | succ E ih =>
      obtain ⟨l, h1, h2, h3, h4⟩ := ih
      have hb := best_le_hope (c (R E)) T (s₀ E)
      rw [Finset.sum_range_succ]
      rcases hf : first W pick f m₀ T (R E) (s₀ E) with _ | e
      · refine ⟨l, h1, h2, h3.trans (keep E), ?_⟩
        have := calm (R E) T (s₀ E) hf
        push_cast; linarith
      · obtain ⟨a1, a2, -⟩ := found hpick m₀ (R E) T (s₀ E) hf
        refine ⟨e :: l, fun x hx => ?_, ⟨W.less h3 a1, h2⟩, (h3.cons_cons e).trans (take E e hf), ?_⟩
        · rcases List.mem_cons.1 hx with rfl | hx
          · exact promising_less less ((List.sublist_append_right l _).trans h3) le_rfl a2
          · exact h1 x hx
        · have g1 : best f r T (s₀ E) ≤ T * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH T _
          have g2 := still_nonneg (pick := pick) (f := f) (fun s a => (h s a).1) (R E) T (s₀ E)
          have g3 : 0 ≤ m₀ * H + T * δ := by positivity
          rw [List.length_cons]; push_cast; linarith
  obtain ⟨l, h1, h2, -, h4⟩ := main
  have h5 : (l.length : ℝ) ≤ M := by exact_mod_cast hM l h1 h2
  have h6 : T * H * l.length ≤ T * H * M := by gcongr
  linarith

end Trips

/-! ### Features in place of a covering -/

section Span
variable {S A V : Type*} [Fintype A] [Nonempty A] [AddCommGroup V] [Module ℝ V] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- What the record spans. -/
def reach {E : Type*} (φ : E → V) (K : List E) : Submodule ℝ V := Submodule.span ℝ (φ '' {e | e ∈ K})

lemma reach_mono {E : Type*} (φ : E → V) {K K' : List E} (h : K.Sublist K') : reach φ K ≤ reach φ K' := Submodule.span_mono (Set.image_mono fun _ he => h.subset he)

/-- New is what isn't a weighted sum of what was recorded. -/
def outside {E : Type*} (φ : E → V) : News E := ⟨fun K e => φ e ∉ reach φ K, fun h _ he he' => he (reach_mono φ h he')⟩

/-- Pay and outcome that are linear in the features are settled by the record wherever nothing is new. -/
theorem settled {E Y : Type*} [AddCommGroup Y] [Module ℝ Y] (φ : E → V) {w w' : V →ₗ[ℝ] Y} {K : List E} (h : ∀ e ∈ K, w (φ e) = w' (φ e)) {e : E} (he : ¬ (outside φ).new K e) : w (φ e) = w' (φ e) :=
  LinearMap.eqOn_span (s := φ '' {e | e ∈ K}) (fun x hx => by obtain ⟨e, he, rfl⟩ := hx; exact h e he) (not_not.1 he)

/-- **The dimension of the promising part.** Acts of `P`, each new to those before, are at most as many as the dimensions that `P` adds to the record. -/
theorem dims [FiniteDimensional ℝ V] {E : Type*} (φ : E → V) (K : List E) (P : Set E) : ∀ l : List E, (∀ e ∈ l, e ∈ P) → Fresh (outside φ) K l →
    l.length + Module.finrank ℝ (reach φ K) ≤ Module.finrank ℝ (Submodule.span ℝ (φ '' ({e | e ∈ K} ∪ P))) := by
  intro l hl hf
  have h1 : ∀ l : List E, Fresh (outside φ) K l → l.length + Module.finrank ℝ (reach φ K) ≤ Module.finrank ℝ (reach φ (l ++ K)) := fun l => by
    induction l with
    | nil => intro _; simp
    | cons e l ih =>
      rintro ⟨a1, a2⟩
      have h3 : reach φ (l ++ K) < reach φ (e :: l ++ K) := lt_of_le_of_ne (reach_mono φ (List.sublist_cons_self _ _)) fun h => a1 (by
        rw [h]; exact Submodule.subset_span ⟨e, List.mem_cons_self, rfl⟩)
      have h4 := Submodule.finrank_lt_finrank_of_lt h3
      have h5 := ih a2
      rw [List.length_cons]; omega
  refine (h1 l hf).trans (Submodule.finrank_mono (Submodule.span_mono (Set.image_mono fun e he => ?_)))
  rcases List.mem_append.1 he with h | h
  · exact Or.inr (hl e h)
  · exact Or.inl h

open Classical in
/-- What a record leaves possible if pay and outcome are linear in `φ`: one thing where nothing is new, else any pay up to `H` and any state of `to_`. -/
noncomputable def left (φ : S × A → V) (hr : ∀ s a, r s a ≤ H) (to_ : S → A → Finset S) (hf : ∀ s a, f s a ∈ to_ s a) (K : List (S × A)) : Claim f r H where
  p s a := if (outside φ).new K (s, a) then H else r s a
  dest s a := if (outside φ).new K (s, a) then to_ s a else {f s a}
  mem s a := by split_ifs; exacts [hf s a, Finset.mem_singleton_self _]
  le s a := by split_ifs; exacts [hr s a, le_rfl]
  most s a := by split_ifs; exacts [le_rfl, hr s a]

/-- **Take care: `pick` may depend on the world here**, so this says nothing about learning. `review/trips`, `linear_life_fair`, is the version with one rule for all worlds of the class. -/
theorem linear_life [FiniteDimensional ℝ V] (φ : S × A → V) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) (to_ : S → A → Finset S) (hf : ∀ s a, f s a ∈ to_ s a) :
    ∃ pick : List (S × A) → ℕ → S → A, ∀ (m₀ T : ℕ) (K : List (S × A)) (s₀ : ℕ → S) (E : ℕ),
      ∑ j ∈ Finset.range E, (best f r T (s₀ j) - pay (outside φ) pick f r T (rec_ (outside φ) pick f T s₀ K j) (s₀ j)) ≤
        T * H * ((Module.finrank ℝ (Submodule.span ℝ (φ '' ({e | e ∈ K} ∪ Promising (left φ (fun s a => (h s a).2) to_ hf K) m₀ T))) - Module.finrank ℝ (reach φ K) : ℕ) : ℝ) + E * (m₀ * H) := by
  set c := left φ (fun s a => (h s a).2) to_ hf
  have h1 : ∀ K n s, ∃ a, hope (c K) (n + 1) s = by_ (c K) n s a := fun K n s => by
    obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) fun a => by_ (c K) n s a
    exact ⟨a, ha⟩
  choose pick hpick using h1
  refine ⟨pick, fun m₀ T K s₀ E => ?_⟩
  have := trips (W := outside φ) h hpick (fun {K K'} hK s a => ?_) (fun K n s a hk => ?_) le_rfl m₀ T _ K s₀ (fun l hl hf => Nat.le_sub_of_add_le (dims φ K _ l hl hf)) E
  · simpa using this
  · by_cases h2 : (outside φ).new K' (s, a)
    · simp [c, left, h2, (outside φ).less hK h2]
    · by_cases h3 : (outside φ).new K (s, a)
      · simp [c, left, h2, h3, (h s a).2, hf s a]
      · simp [c, left, h2, h3]
  · simp [by_, c, left, hk]

end Span

/-! ### The ellipsoid -/

section Ellipsoid
variable {k E : Type*} [Fintype k] [DecidableEq k] {lam : ℝ} {φ : E → k → ℝ}

/-- What a linear memory holds after the writes `K`, with weight `lam` on small weights. -/
noncomputable def info (lam : ℝ) (φ : E → k → ℝ) : List E → Matrix k k ℝ
  | [] => lam • 1
  | e :: K => info lam φ K + vecMulVec (φ e) (φ e)

/-- Its squared width at `x`. -/
noncomputable def width (lam : ℝ) (φ : E → k → ℝ) (K : List E) (x : k → ℝ) : ℝ := x ⬝ᵥ (info lam φ K)⁻¹ *ᵥ x

lemma outer_pos (x : k → ℝ) : (vecMulVec x x).PosSemidef := by simpa using posSemidef_vecMulVec_self_star x

lemma info_pos (h : 0 < lam) : ∀ K : List E, (info lam φ K).PosDef
  | [] => PosDef.one.smul h
  | e :: K => (info_pos h K).add_posSemidef (outer_pos _)

lemma info_form (K : List E) (z : k → ℝ) : z ⬝ᵥ info lam φ K *ᵥ z = lam * (z ⬝ᵥ z) + (K.map fun e => (φ e ⬝ᵥ z) ^ 2).sum := by
  induction K with
  | nil => simp [info, smul_mulVec]
  | cons e K ih =>
    rw [info, add_mulVec, dotProduct_add, ih, List.map_cons, List.sum_cons, vecMulVec_mulVec, dotProduct_smul, dotProduct_comm z (φ e)]
    simp only [op_smul_eq_smul, smul_eq_mul]; ring

lemma back (h : 0 < lam) (K : List E) (x : k → ℝ) : info lam φ K *ᵥ (info lam φ K)⁻¹ *ᵥ x = x := by
  rw [mulVec_mulVec, mul_nonsing_inv _ (info_pos h K).det_pos.ne'.isUnit, one_mulVec]

lemma width_less (h : 0 < lam) {K K' : List E} (hK : K.Sublist K') (x : k → ℝ) : width lam φ K' x ≤ width lam φ K x := by
  set y := (info lam φ K')⁻¹ *ᵥ x with hy
  have h1 : info lam φ K' *ᵥ y = x := back h K' x
  have h2 : y ⬝ᵥ info lam φ K' *ᵥ y = width lam φ K' x := by rw [h1, dotProduct_comm]; rfl
  have h3 : y ⬝ᵥ info lam φ K *ᵥ y ≤ width lam φ K' x := by
    rw [← h2, info_form, info_form]
    have : (K.map fun e => (φ e ⬝ᵥ y) ^ 2).sum ≤ (K'.map fun e => (φ e ⬝ᵥ y) ^ 2).sum := (hK.map _).sum_le_sum fun a ha => by
      obtain ⟨e, -, rfl⟩ := List.mem_map.1 ha; positivity
    linarith
  have h4 := Gaussian.form_sq_le (info_pos (φ := φ) h K).inv x (info lam φ K *ᵥ y)
  have h5 : (info lam φ K)⁻¹ *ᵥ info lam φ K *ᵥ y = y := by rw [mulVec_mulVec, nonsing_inv_mul _ (info_pos h K).det_pos.ne'.isUnit, one_mulVec]
  rw [h5, dotProduct_comm (info lam φ K *ᵥ y) y] at h4
  have h6 : x ⬝ᵥ y = width lam φ K' x := rfl
  rw [h6] at h4
  have h7 : 0 ≤ width lam φ K' x := Gaussian.form_nonneg (info_pos h K').inv x
  have h8 : 0 ≤ width lam φ K x := Gaussian.form_nonneg (info_pos h K).inv x
  rcases h7.eq_or_lt with h9 | h9
  · rw [← h9]; exact h8
  · have : width lam φ K' x * width lam φ K' x ≤ width lam φ K x * width lam φ K' x := by
      calc _ = width lam φ K' x ^ 2 := by ring
        _ ≤ _ := h4.trans (mul_le_mul_of_nonneg_left h3 h8)
    exact le_of_mul_le_mul_right this h9

/-- New is what the memory is wider at than `u`. -/
noncomputable def wide (h : 0 < lam) (φ : E → k → ℝ) (u : ℝ) : News E := ⟨fun K e => u < width lam φ K (φ e), fun hK _ he => he.trans_le (width_less h hK _)⟩

/-- **How far a memory of small width is off.** The truth is `θ · φ` up to `ξ e` at each recorded act. Then the least squares reading errs, squared, by at most the width times `lam |θ|²` and the sum of the `ξ²`. -/
theorem misfit (h : 0 < lam) (θ : k → ℝ) (ξ : E → ℝ) (K : List E) (x : k → ℝ) :
    (x ⬝ᵥ (info lam φ K)⁻¹ *ᵥ (K.map fun e => (φ e ⬝ᵥ θ + ξ e) • φ e).sum - x ⬝ᵥ θ) ^ 2 ≤ width lam φ K x * (lam * (θ ⬝ᵥ θ) + (K.map fun e => ξ e ^ 2).sum) := by
  set b := (K.map fun e => (φ e ⬝ᵥ θ + ξ e) • φ e).sum - info lam φ K *ᵥ θ with hb
  have e1 : x ⬝ᵥ (info lam φ K)⁻¹ *ᵥ (K.map fun e => (φ e ⬝ᵥ θ + ξ e) • φ e).sum - x ⬝ᵥ θ = x ⬝ᵥ (info lam φ K)⁻¹ *ᵥ b := by
    rw [hb, mulVec_sub, dotProduct_sub, mulVec_mulVec, nonsing_inv_mul _ (info_pos h K).det_pos.ne'.isUnit, one_mulVec]
  have hzb : ∀ z : k → ℝ, z ⬝ᵥ b = (K.map fun e => ξ e * (φ e ⬝ᵥ z)).sum - lam * (θ ⬝ᵥ z) := fun z => by
    rw [hb]
    clear_value b; clear hb e1 b
    induction K with
    | nil => simp [info, smul_mulVec, dotProduct_comm]
    | cons e K ih =>
      rw [List.map_cons, List.sum_cons, info, add_mulVec, vecMulVec_mulVec, List.map_cons, List.sum_cons]
      rw [show ((φ e ⬝ᵥ θ + ξ e) • φ e + (K.map fun e => (φ e ⬝ᵥ θ + ξ e) • φ e).sum - (info lam φ K *ᵥ θ + MulOpposite.op (φ e ⬝ᵥ θ) • φ e)) = ξ e • φ e + ((K.map fun e => (φ e ⬝ᵥ θ + ξ e) • φ e).sum - info lam φ K *ᵥ θ) by
        rw [add_smul, op_smul_eq_smul]; abel]
      rw [dotProduct_add, ih, dotProduct_smul, smul_eq_mul, dotProduct_comm z]; ring
  set z := (info lam φ K)⁻¹ *ᵥ b with hz
  set G := lam * (θ ⬝ᵥ θ) + (K.map fun e => ξ e ^ 2).sum with hG
  have hzz : z ⬝ᵥ b = lam * (z ⬝ᵥ z) + (K.map fun e => (φ e ⬝ᵥ z) ^ 2).sum := by rw [← info_form (lam := lam) K z, hz, back h]
  have h2 : 2 * (z ⬝ᵥ b) ≤ G + z ⬝ᵥ b := by
    have a1 : (K.map fun e => ξ e * (φ e ⬝ᵥ z)).sum * 2 ≤ (K.map fun e => ξ e ^ 2).sum + (K.map fun e => (φ e ⬝ᵥ z) ^ 2).sum := by
      rw [← List.sum_map_add, ← List.sum_map_mul_right]
      exact List.sum_le_sum fun e _ => by nlinarith [sq_nonneg (ξ e - φ e ⬝ᵥ z)]
    have a2 : -(θ ⬝ᵥ z) * 2 ≤ θ ⬝ᵥ θ + z ⬝ᵥ z := by
      simp only [dotProduct, ← Finset.sum_neg_distrib, Finset.sum_mul, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (θ i + z i)]
    have a3 := mul_le_mul_of_nonneg_left a2 h.le
    conv_lhs => rw [hzb]
    rw [hzz]; linarith
  have h3 := Gaussian.form_sq_le (info_pos (φ := φ) h K).inv x b
  rw [e1]
  refine h3.trans (mul_le_mul_of_nonneg_left ?_ (Gaussian.form_nonneg (info_pos h K).inv x))
  rw [dotProduct_comm] at h2
  change b ⬝ᵥ z ≤ G
  rw [dotProduct_comm b z] at h2 ⊢
  linarith

/-- What was new adds up in the volume. -/
lemma volume (h : 0 < lam) {u : ℝ} (hu : 0 ≤ u) : ∀ l : List E, Fresh (wide h φ u) [] l → l.length * Real.log (1 + u) + Real.log (info lam φ ([] : List E)).det ≤ Real.log (info lam φ l).det
  | [], _ => by simp
  | e :: l, ⟨h1, h2⟩ => by
    have h3 := volume h hu l h2
    have hP := (info_pos (φ := φ) h l).inv
    have h4 := Gaussian.logdet_step (φ := φ e) one_pos hP
    have h5 : (Belief.stepP 1 (φ e) (info lam φ l)⁻¹)⁻¹ = info lam φ (e :: l) := by
      rw [Belief.stepP_inv one_pos hP, nonsing_inv_nonsing_inv _ (info_pos h l).det_pos.ne'.isUnit, inv_one, one_smul]; rfl
    have h6 : Real.log (Belief.stepP 1 (φ e) (info lam φ l)⁻¹).det = - Real.log (info lam φ (e :: l)).det := by
      rw [← h5, det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv, neg_neg]
    rw [h6, det_nonsing_inv, Ring.inverse_eq_inv', Real.log_inv, div_one] at h4
    have h7 : u < width lam φ (l ++ []) (φ e) := h1
    rw [List.append_nil] at h7
    have h8 : Real.log (1 + u) ≤ Real.log (1 + φ e ⬝ᵥ (info lam φ l)⁻¹ *ᵥ φ e) := Real.log_le_log (by linarith) (by unfold width at h7; linarith)
    rw [List.length_cons]; push_cast; linarith

lemma mulVec_diagonal_dot (w x : k → ℝ) : x ⬝ᵥ diagonal w *ᵥ x = ∑ i, w i * x i ^ 2 := by
  simp only [dotProduct, mulVec_diagonal]; exact Finset.sum_congr rfl fun i _ => by ring

lemma det_two {X C : Matrix k k ℝ} (hX : X.PosDef) (hC : C.PosDef) : Real.log X.det ≤ Real.log C.det + (C⁻¹ * X).trace - Fintype.card k := by
  rcases isEmpty_or_nonempty k with h0 | h0
  · simp
  obtain ⟨B, hB⟩ : ∃ B : Matrix k k ℝ, C⁻¹ = Bᴴ * B := by
    open scoped MatrixOrder in
    exact CStarAlgebra.nonneg_iff_eq_star_mul_self.1 (nonneg_iff_posSemidef.2 hC.inv.posSemidef)
  rw [conjTranspose_eq_transpose_of_trivial] at hB
  have hd : 0 < (C⁻¹).det := hC.inv.det_pos
  have hBd : B.det ≠ 0 := fun h => by rw [hB, det_mul, h, mul_zero] at hd; exact lt_irrefl _ hd
  have hM : (B * X * Bᵀ).PosDef := by
    have := hX.mul_mul_conjTranspose_same (B := B) (Matrix.vecMul_injective_of_isUnit ((isUnit_iff_isUnit_det B).2 hBd.isUnit))
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have h1 : (B * X * Bᵀ).det = X.det * (C.det)⁻¹ := by
    rw [det_mul, det_mul, ← Ring.inverse_eq_inv', ← det_nonsing_inv, hB, det_mul]; ring
  have h2 : (B * X * Bᵀ).trace = (C⁻¹ * X).trace := by rw [trace_mul_comm, ← Matrix.mul_assoc, ← hB]
  have h3 := Gaussian.logdet_le_trace hM
  have hc : (0:ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have h4 := Real.log_le_sub_one_of_pos (div_pos hM.trace_pos hc)
  have h5 := mul_le_mul_of_nonneg_left h4 hc.le
  rw [h1, Real.log_mul hX.det_pos.ne' (inv_pos.2 hC.det_pos).ne', Real.log_inv] at h3
  rw [mul_sub, mul_one, mul_div_cancel₀ _ hc.ne', h2] at h5
  rw [h2] at h3
  linarith

/-- **The dimension of the promising part, for an ellipsoid.** `C` is any ellipsoid that holds the acts of `P` to size `q`. The number of acts of `P`, each wider than `u` to a memory of those before, times `log (1 + u)`, is at most the volume of `C` and what sticks out. -/
theorem ellipsoid_dims (h : 0 < lam) {u q : ℝ} (hu : 0 ≤ u) {C : Matrix k k ℝ} (hC : C.PosDef) (P : Set E) (hP : ∀ e ∈ P, φ e ⬝ᵥ C⁻¹ *ᵥ φ e ≤ q) (l : List E) (hl : ∀ e ∈ l, e ∈ P) (hf : Fresh (wide h φ u) [] l) :
    l.length * Real.log (1 + u) ≤ Real.log C.det + (C⁻¹).trace - Fintype.card k + l.length * (q / lam) := by
  have h1 := volume h hu l hf
  have h2 := det_two (info_pos (φ := φ) h l) (hC.smul h)
  have h3 : ((lam • C)⁻¹ * info lam φ l).trace = lam⁻¹ * (C⁻¹ * info lam φ l).trace := by
    have : (lam • C)⁻¹ = lam⁻¹ • C⁻¹ := inv_eq_left_inv (by rw [smul_mul_smul_comm, inv_mul_cancel₀ h.ne', nonsing_inv_mul _ hC.det_pos.ne'.isUnit, one_smul])
    rw [this, smul_mul, trace_smul, smul_eq_mul]
  have h4 : ∀ l : List E, (∀ e ∈ l, e ∈ P) → (C⁻¹ * info lam φ l).trace ≤ lam * (C⁻¹).trace + l.length * q := fun l => by
    induction l with
    | nil => intro _; simp [info]
    | cons e l ih =>
      intro hl
      have a1 := ih fun x hx => hl x (List.mem_cons_of_mem _ hx)
      have a2 := hP e (hl e List.mem_cons_self)
      rw [info, Matrix.mul_add, trace_add, mul_vecMulVec, trace_vecMulVec, dotProduct_comm, List.length_cons]; push_cast; linarith
  have h5 : Real.log (lam • C).det = Real.log (info lam φ ([] : List E)).det + Real.log C.det := by
    have hc : (0:ℝ) < lam ^ Fintype.card k := by positivity
    rw [det_smul, info, det_smul, det_one, mul_one, Real.log_mul hc.ne' hC.det_pos.ne']
  have h6 := mul_le_mul_of_nonneg_left (h4 l hl) (inv_pos.2 h).le
  have h7 : lam⁻¹ * (lam * (C⁻¹).trace + l.length * q) = (C⁻¹).trace + l.length * (q / lam) := by field_simp
  rw [h3, h5] at h2
  linarith

/-- **`p` large directions, and little outside them.** Promising acts have squared size at most `L` within the directions `J`, `p` of them, and at most `τ` outside. Then `n` of them, each wider than `u` to a memory of those before, obey `n log (1 + u) ≤ p log (1 + n L / (p lam)) + n τ / lam`. The number of all directions doesn't come in. (`J` are coordinates here; the width doesn't change if the axes are turned.) -/
theorem few_directions (h : 0 < lam) {u L τ : ℝ} (hu : 0 ≤ u) (hL : 0 ≤ L) (J : Finset k) (hJ : J.Nonempty) (P : Set E) (h1 : ∀ e ∈ P, ∑ i ∈ J, φ e i ^ 2 ≤ L) (h2 : ∀ e ∈ P, ∑ i ∈ Jᶜ, φ e i ^ 2 ≤ τ) (l : List E) (hl : ∀ e ∈ l, e ∈ P) (hf : Fresh (wide h φ u) [] l) :
    l.length * Real.log (1 + u) ≤ J.card * Real.log (1 + l.length * L / (J.card * lam)) + l.length * (τ / lam) := by
  have hp : (0:ℝ) < J.card := by exact_mod_cast hJ.card_pos
  set z : ℝ := 1 + l.length * L / (J.card * lam) with hz
  have hz0 : 0 < z := by positivity
  set w : k → ℝ := fun i => if i ∈ J then z else 1 with hw
  have hw0 : ∀ i, 0 < w i := fun i => by simp only [hw]; split_ifs; exacts [hz0, one_pos]
  have hC : (diagonal w).PosDef := posDef_diagonal_iff.2 hw0
  have hinv : (diagonal w)⁻¹ = diagonal fun i => (w i)⁻¹ := inv_eq_left_inv (by rw [diagonal_mul_diagonal, ← diagonal_one]; congr 1; ext i; exact inv_mul_cancel₀ (hw0 i).ne')
  have split : ∀ g : k → ℝ, ∑ i, g i = ∑ i ∈ J, g i + ∑ i ∈ Jᶜ, g i := fun g => (Finset.sum_add_sum_compl J g).symm
  have h3 := ellipsoid_dims h hu hC P (q := L / z + τ) (fun e he => by
    rw [hinv, mulVec_diagonal_dot, split]
    refine add_le_add ?_ ?_
    · rw [div_eq_mul_inv, mul_comm]
      calc _ = ∑ i ∈ J, z⁻¹ * φ e i ^ 2 := Finset.sum_congr rfl fun i hi => by simp only [hw, ite_eq_left hi]
        _ = z⁻¹ * ∑ i ∈ J, φ e i ^ 2 := by rw [Finset.mul_sum]
        _ ≤ _ := mul_le_mul_of_nonneg_left (h1 e he) (inv_pos.2 hz0).le
    · calc _ = ∑ i ∈ Jᶜ, φ e i ^ 2 := Finset.sum_congr rfl fun i hi => by simp only [hw, ite_eq_right (Finset.mem_compl.1 hi), inv_one, one_mul]
        _ ≤ _ := h2 e he) l hl hf
  have h4 : Real.log (diagonal w).det = J.card * Real.log z := by
    rw [det_diagonal, Real.log_prod fun i _ => (hw0 i).ne', split,
      Finset.sum_congr rfl fun i hi => show Real.log (w i) = Real.log z by simp only [hw, ite_eq_left hi],
      Finset.sum_congr rfl fun i hi => show Real.log (w i) = 0 by simp only [hw, ite_eq_right (Finset.mem_compl.1 hi), Real.log_one]]
    simp
  have h5 : ((diagonal w)⁻¹).trace = J.card * z⁻¹ + (Fintype.card k - J.card) := by
    rw [hinv, trace_diagonal, split,
      Finset.sum_congr rfl fun i hi => show (w i)⁻¹ = z⁻¹ by simp only [hw, ite_eq_left hi],
      Finset.sum_congr rfl fun i hi => show (w i)⁻¹ = 1 by simp only [hw, ite_eq_right (Finset.mem_compl.1 hi), inv_one]]
    simp [Finset.card_compl, Nat.cast_sub (Finset.card_le_univ J)]
  have h6 : (J.card : ℝ) * z⁻¹ + l.length * (L / z / lam) = J.card := by
    have : (J.card : ℝ) * z = J.card + l.length * L / lam := by rw [hz]; field_simp
    field_simp at this ⊢; linarith
  rw [h4, h5] at h3
  have h7 : (l.length : ℝ) * ((L / z + τ) / lam) = l.length * (L / z / lam) + l.length * (τ / lam) := by ring
  rw [h7] at h3; linarith

end Ellipsoid

/-! ### What any learner must pay -/

section Lower
variable {d : ℕ}

/-- `d` ways to begin a trip; in world `i` the way `i` pays for the whole trip, the others nothing. What a rule does in trip `t`, given what the trips before have paid. -/
def does (g : List Bool → Fin d) (i : Fin d) : ℕ → List Bool × Fin d
  | 0 => ([], g [])
  | t + 1 => let H := decide ((does g i t).2 = i) :: (does g i t).1; (H, g H)

/-- **Half a trip for each feature is lost by every learner.** Pay is linear in `d` features here, one for each way. Over the `d` worlds together any rule has at least `d (d - 1) / 2` trips that pay nothing, so `(d - 1) / 2` in the mean. -/
theorem must_pay (g : List Bool → Fin d) {E : ℕ} (hE : d ≤ E) : (d : ℝ) * (d - 1) / 2 ≤ ∑ i : Fin d, ∑ t ∈ Finset.range E, if (does g i t).2 = i then (0:ℝ) else 1 := by
  have h1 : ∀ (i : Fin d) (t : ℕ), (∀ s < t, g (List.replicate s false) ≠ i) → (does g i t).1 = List.replicate t false ∧ (does g i t).2 = g (List.replicate t false) := fun i t => by
    induction t with
    | zero => intro _; exact ⟨rfl, rfl⟩
    | succ t ih =>
      intro h
      obtain ⟨a1, a2⟩ := ih fun s hs => h s (hs.trans (Nat.lt_succ_self t))
      have a3 : decide ((does g i t).2 = i) = false := decide_eq_false (by rw [a2]; exact h t (Nat.lt_succ_self t))
      have a4 : (does g i (t + 1)).1 = List.replicate (t + 1) false := by rw [does]; simp only [a3, a1]; rfl
      exact ⟨a4, by rw [← a4]; rfl⟩
  have h2 : ∀ t < d, (d : ℝ) - 1 - t ≤ ∑ i : Fin d, if (does g i t).2 = i then (0:ℝ) else 1 := fun t _ => by
    set X := (Finset.range (t + 1)).image fun s => g (List.replicate s false)
    have h3 : ∀ i ∉ X, (does g i t).2 ≠ i := fun i hi => by
      have h4 : ∀ s < t + 1, g (List.replicate s false) ≠ i := fun s hs h => hi (Finset.mem_image.2 ⟨s, Finset.mem_range.2 hs, h⟩)
      rw [(h1 i t fun s hs => h4 s (hs.trans (Nat.lt_succ_self t))).2]; exact h4 t (Nat.lt_succ_self t)
    have h5 : X.card ≤ t + 1 := Finset.card_image_le.trans (Finset.card_range _).le
    have h6 : ((Finset.univ \ X).card : ℝ) = d - X.card := by
      rw [Finset.card_sdiff_of_subset (Finset.subset_univ _), Nat.cast_sub (Finset.card_le_card (Finset.subset_univ _)), Finset.card_univ, Fintype.card_fin]
    calc _ ≤ (d : ℝ) - X.card := by have : (X.card : ℝ) ≤ t + 1 := by exact_mod_cast h5
                                    linarith
      _ = ∑ i ∈ Finset.univ \ X, (1:ℝ) := by rw [Finset.sum_const, nsmul_eq_mul, mul_one, h6]
      _ ≤ ∑ i ∈ Finset.univ \ X, (if (does g i t).2 = i then (0:ℝ) else 1) := Finset.sum_le_sum fun i hi => by rw [ite_eq_right (h3 i (Finset.mem_sdiff.1 hi).2)]
      _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg Finset.sdiff_subset fun i _ _ => by split_ifs <;> norm_num
  rw [Finset.sum_comm]
  have h7 : ∀ n : ℕ, ∑ t ∈ Finset.range n, ((d : ℝ) - 1 - t) = n * (d - 1) - n * (n - 1) / 2 := fun n => by
    induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih]; push_cast; ring
  calc _ = ∑ t ∈ Finset.range d, ((d : ℝ) - 1 - t) := by rw [h7]; ring
    _ ≤ ∑ t ∈ Finset.range d, ∑ i : Fin d, (if (does g i t).2 = i then (0:ℝ) else 1) := Finset.sum_le_sum fun t ht => h2 t (Finset.mem_range.1 ht)
    _ ≤ _ := Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 hE) fun t _ _ => Finset.sum_nonneg fun i _ => by split_ifs <;> norm_num

end Lower

/-! ### Pay that hope does not show -/

section Hidden
variable {C D P η : ℝ}

/-- Mean loss over `n` trips while something hidden is not found: a trip goes outside what hope proposes with chance `η`, at a loss of `C`, and then finds it with chance `P`. Until then each trip lacks `D`. The going outside is kept up. -/
noncomputable def lacking (C D P η : ℝ) : ℕ → ℝ
  | 0 => 0
  | n + 1 => η * C + D + (η * P * (n * (η * C)) + (1 - η * P) * lacking C D P η n)

/-- **What a fixed share outside hope costs**, and how soon it pays. -/
theorem outside_share (hD : 0 ≤ D) (h0 : 0 < η * P) (h1 : η * P ≤ 1) : ∀ n : ℕ, lacking C D P η n ≤ n * (η * C) + D / (η * P)
  | 0 => by simp only [lacking, Nat.cast_zero, zero_mul, zero_add]; positivity
  | n + 1 => by
    have h2 := mul_le_mul_of_nonneg_left (outside_share hD h0 h1 n) (sub_nonneg.2 h1)
    have h3 : η * P * (D / (η * P)) = D := by rw [← mul_div_assoc, mul_comm, mul_div_assoc, div_self h0.ne', mul_one]
    rw [lacking]; push_cast
    nlinarith

/-- **The price of allowing for it, for every rule.** A rule goes outside hope in trip `t` with chance `v t`, as long as nothing is found; till then nothing tells it if there is anything. If there is nothing it loses `C ∑ v`; if there is, `D` in every trip before it is found. To make the second small, `P ∑ v` can't be small. -/
theorem price {v : ℕ → ℝ} (hv : ∀ t, 0 ≤ v t ∧ v t ≤ 1) (hP : 0 ≤ P) (hP1 : P ≤ 1) (hD : 0 ≤ D) (E : ℕ) : E * D * (1 - P * ∑ t ∈ Finset.range E, v t) ≤ ∑ t ∈ Finset.range E, D * ∏ s ∈ Finset.range t, (1 - P * v s) := by
  have h1 : ∀ t, 1 - P * ∑ s ∈ Finset.range t, v s ≤ ∏ s ∈ Finset.range t, (1 - P * v s) ∧ ∏ s ∈ Finset.range t, (1 - P * v s) ≤ 1 := fun t => by
    induction t with
    | zero => simp
    | succ t ih =>
      have a1 : 0 ≤ P * v t := mul_nonneg hP (hv t).1
      have a2 : P * v t ≤ 1 := (mul_le_mul hP1 (hv t).2 (hv t).1 zero_le_one).trans_eq (one_mul 1)
      rw [Finset.prod_range_succ, Finset.sum_range_succ]
      constructor
      · nlinarith [ih.1, ih.2]
      · nlinarith [ih.1, ih.2, Finset.prod_nonneg fun s (_ : s ∈ Finset.range t) => sub_nonneg.2 ((mul_le_mul hP1 (hv s).2 (hv s).1 zero_le_one).trans_eq (one_mul 1))]
  have h2 : ∀ t ∈ Finset.range E, D * (1 - P * ∑ s ∈ Finset.range E, v s) ≤ D * ∏ s ∈ Finset.range t, (1 - P * v s) := fun t ht => by
    refine mul_le_mul_of_nonneg_left (le_trans ?_ (h1 t).1) hD
    have : ∑ s ∈ Finset.range t, v s ≤ ∑ s ∈ Finset.range E, v s := Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_subset_range.2 (Finset.mem_range.1 ht).le) fun s _ _ => (hv s).1
    linarith [mul_le_mul_of_nonneg_left this hP]
  calc _ = ∑ t ∈ Finset.range E, D * (1 - P * ∑ s ∈ Finset.range E, v s) := by rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring
    _ ≤ _ := Finset.sum_le_sum h2

end Hidden
end Trips
end Bamdp

#print axioms Bamdp.Trips.quiet
#print axioms Bamdp.Trips.found
#print axioms Bamdp.Trips.trips
#print axioms Bamdp.Trips.trips_all
#print axioms Bamdp.Trips.trips_even
#print axioms Bamdp.Trips.settled
#print axioms Bamdp.Trips.dims
#print axioms Bamdp.Trips.linear_life
#print axioms Bamdp.Trips.width_less
#print axioms Bamdp.Trips.misfit
#print axioms Bamdp.Trips.volume
#print axioms Bamdp.Trips.ellipsoid_dims
#print axioms Bamdp.Trips.few_directions
#print axioms Bamdp.Trips.must_pay
#print axioms Bamdp.Trips.outside_share
#print axioms Bamdp.Trips.price
