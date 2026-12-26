import BamdpLadder

/-!
`BamdpLadder`, read against its prose.

* `between`: a piece that fits is `Φ - best` within the factor `κ`, at every record.
* `always`: pieces that fit at every rung and aren't exact are there in every life, for any `κ ≥ 1`: a part `1/κ` of what is left. Then the bound on the critic is an equality.
* `tight`: one state, two acts. The bound on the agent is met to the letter at rung `k`, from `start`: it loses `(κ - 1) (1 - 1/κ)^k (M - r)` at each act, `N` times that in the life. The length of life is in `Φ - best`.
* `slip`: with an error `e` beside the factor, `(κ - 1) (1 - 1/κ)^k (Φ - best) + 2 κ n e`: `n` comes back, the number of rungs doesn't. `slip_needed`: `n e` is lost even by an exact critic.
* `tolls`: one rung with errors that vary: those of `below` count along the best agent's life, those of `pays` along one's own.
* `unseen`: `below` broken only at an act the agent never takes. All temporal difference errors of its life are nought by its critic, and it loses all there is.
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace Ladder
namespace Checks
variable {H A O : Type*} [Fintype O] {L : Life H A O} {Φ U : ℕ → H → ℝ} {κ e : ℝ} {π σ : ℕ → H → A}

section Best
variable [Fintype A] [Nonempty A]

theorem between (hκ : 0 < κ) (hΦ : Top L Φ) (h : Fits L Φ U κ π) (n x) : (Φ n x - best L n x) / κ ≤ U n x ∧ U n x ≤ Φ n x - best L n x := by
  have h1 := (rung hκ hΦ h n x).1
  have h2 := best_le (h.top hΦ) n x
  refine ⟨?_, by linarith⟩
  have : (1 - 1 / κ) * (Φ n x - best L n x) = Φ n x - best L n x - (Φ n x - best L n x) / κ := by ring
  linarith

lemma price_mix (b n x a) : price L (fun n x => best L n x + b * (Φ n x - best L n x)) n x a = (1 - b) * price L (best L) n x a + b * price L Φ n x a := by
  have : ∑ o, L.p x a o * (L.pay x a o + (best L n (L.next x a o) + b * (Φ n (L.next x a o) - best L n (L.next x a o)))) =
      (1 - b) * ∑ o, L.p x a o * (L.pay x a o + best L n (L.next x a o)) + b * ∑ o, L.p x a o * (L.pay x a o + Φ n (L.next x a o)) := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun o _ => by ring
  simp only [price, this]; ring

lemma drop_mix (b n x a) : drop L (fun n x => b * (Φ n x - best L n x)) n x a = b * (price L Φ n x a - price L (best L) n x a) := by
  have : ∑ o, L.p x a o * (b * (Φ n (L.next x a o) - best L n (L.next x a o))) =
      b * (∑ o, L.p x a o * (L.pay x a o + Φ n (L.next x a o)) - ∑ o, L.p x a o * (L.pay x a o + best L n (L.next x a o))) := by
    rw [← sum_sub_distrib, mul_sum]; exact sum_congr rfl fun o _ => by ring
  simp only [drop, price, this]; ring

/-- In any life, for any `κ ≥ 1` and any first critic no act beats. -/
theorem always (hκ : 1 ≤ κ) (hΦ : Top L Φ) : ∃ (U : ℕ → ℕ → H → ℝ) (π : ℕ → ℕ → H → A), (∀ k, Fits L (after Φ U k) (U k) κ (π k)) ∧ ∀ k n x, after Φ U k n x - best L n x = (1 - 1 / κ) ^ k * (Φ n x - best L n x) := by
  have k0 : 0 < κ := by linarith
  have q0 : 0 ≤ 1 - 1 / κ := sub_nonneg.2 ((div_le_one k0).2 hκ)
  have q1 : 1 - 1 / κ ≤ 1 := by have := one_div_pos.2 k0; linarith
  let U : ℕ → ℕ → H → ℝ := fun k n x => (1 - 1 / κ) ^ k / κ * (Φ n x - best L n x)
  have ha : ∀ k, after Φ U k = fun n x => best L n x + (1 - 1 / κ) ^ k * (Φ n x - best L n x) := fun k => by
    induction k with
    | zero => funext n x; simp [after]
    | succ k ih => funext n x; simp only [after, ih, U]; ring
  obtain ⟨π, hπ⟩ := best_met (L := L)
  have hz : ∀ n x, price L (best L) n x (π n x) = 0 := fun n x => by
    have h := hπ (n + 1) x
    rw [earn, sum_congr rfl fun o _ => by rw [hπ]] at h
    rw [price, h, sub_self]
  refine ⟨U, fun _ => π, fun k => ⟨fun x => by simp [U, hΦ.1, best], fun n x a => ?_, fun n x => ?_⟩, fun k n x => by rw [ha]; ring⟩
  · have h1 := hΦ.2 n x a
    have h2 := (best_top (L := L)).2 n x a
    have hq := pow_nonneg q0 k
    have hq1 := pow_le_one₀ (n := k) q0 q1
    have h3 : (1 - 1 / κ) ^ k / κ ≤ (1 - 1 / κ) ^ k := div_le_self hq hκ
    rw [ha, price_mix, drop_mix]
    have h5 := mul_le_mul_of_nonneg_right h3 h1
    have h6 := mul_nonneg (div_nonneg hq k0.le) h2
    have h7 := mul_nonneg (sub_nonneg.2 hq1) h2
    linarith
  · rw [ha, price_mix, drop_mix, hz]
    exact le_of_eq (by field_simp; ring)
end Best

/-! ### Where the length of life is -/

/-- One state. Act `true` pays `r`, act `false` pays `s`. -/
def two (r s : ℝ) : Life Unit Bool Unit where
  p _ _ _ := 1
  next _ _ _ := ()
  pay _ a _ := if a then r else s
  nn _ _ _ := zero_le_one
  one _ _ := by simp

lemma two_earn (r s : ℝ) (b : Bool) : ∀ n x, earn (two r s) (fun _ _ => b) n x = n * if b then r else s
  | 0, _ => by simp [earn]
  | n + 1, x => by simp only [earn, two_earn r s b n]; cases b <;> simp [two] <;> ring

lemma two_best {r s : ℝ} (h : s ≤ r) : ∀ n x, best (two r s) n x = n * r := fun n x => by
  refine le_antisymm (best_le (L := two r s) (Φ := fun n _ => n * r) (start fun _ a _ => by cases a <;> simp [two, h]) n x) ?_
  have := earn_le (best_top (L := two r s)) (fun _ _ => true) n x
  rw [two_earn] at this; simpa using this

lemma two_price (r s m : ℝ) (n x a) : price (two r s) (fun n _ => n * m) n x a = m - if a then r else s := by simp [price, two]; ring
lemma two_drop (r s u : ℝ) (n x a) : drop (two r s) (fun n _ => n * u) n x a = u := by simp [drop, two]; ring

/-- **`ladder` is an equality at rung `k`, and what is lost grows with the life.** The first critic is `start`; every rung fits. -/
theorem tight {r M : ℝ} (hκ : 1 < κ) (hM : r < M) (k : ℕ) : ∃ s < r, ∃ (U : ℕ → ℕ → Unit → ℝ) (π : ℕ → ℕ → Unit → Bool),
    Top (two r s) (fun n _ => n * M) ∧ (∀ i, Fits (two r s) (after (fun n _ => n * M) U i) (U i) κ (π i)) ∧
      ∀ n x, best (two r s) n x - earn (two r s) (π k) n x = n * ((κ - 1) * (1 - 1 / κ) ^ k * (M - r)) := by
  have k0 : 0 < κ := by linarith
  set q := 1 - 1 / κ with hq
  have q0 : 0 < q := sub_pos.2 ((div_lt_one k0).2 hκ)
  have g0 : 0 < M - r := by linarith
  have qk := pow_pos q0 k
  set s := r - (κ - 1) * q ^ k * (M - r) with hs
  have hsr : s < r := by have : 0 < (κ - 1) * q ^ k * (M - r) := mul_pos (mul_pos (by linarith) qk) g0; linarith
  let u : ℕ → ℝ := fun i => if i < k then q ^ i * (M - r) / κ else if i = k then q ^ k * (M - r) else 0
  let m : ℕ → ℝ := fun i => if i ≤ k then r + q ^ i * (M - r) else r
  have hm : ∀ i, m (i + 1) = m i - u i := fun i => by
    simp only [m, u]
    rcases lt_trichotomy i k with h | h | h
    · rw [ite_eq_left (by omega : i + 1 ≤ k), ite_eq_left h.le, ite_eq_left h, pow_succ, hq]; ring
    · subst h; simp
    · rw [ite_eq_right (by omega : ¬ i + 1 ≤ k), ite_eq_right (by omega : ¬ i ≤ k), ite_eq_right (by omega : ¬ i < k), ite_eq_right (by omega : ¬ i = k), sub_zero]
  have ha : ∀ i, after (fun n (_ : Unit) => (n : ℝ) * M) (fun i n _ => n * u i) i = fun (n : ℕ) _ => (n : ℝ) * m i := fun i => by
    induction i with
    | zero => funext n x; simp [after, m]
    | succ i ih => funext n x; simp only [after, ih, hm]; ring
  have hu : ∀ i, u i ≤ m i - r := fun i => by
    simp only [m, u]
    have := mul_pos (pow_pos q0 i) g0
    rcases lt_trichotomy i k with h | h | h
    · rw [ite_eq_left h.le, ite_eq_left h]; have := div_le_self this.le hκ.le; linarith
    · subst h; simp
    · rw [ite_eq_right (by omega : ¬ i ≤ k), ite_eq_right (by omega : ¬ i < k), ite_eq_right (by omega : ¬ i = k)]; linarith
  refine ⟨s, hsr, fun i n _ => n * u i, fun i _ _ => decide (i ≠ k), start fun _ a _ => by cases a <;> simp [two] <;> linarith, fun i => ⟨fun x => by simp, fun n x a => ?_, fun n x => ?_⟩, fun n x => ?_⟩
  · rw [ha, two_price, two_drop]
    have := hu i
    cases a <;> simp <;> linarith
  · rw [ha, two_price, two_drop]
    by_cases h : i = k
    · subst h; simp [m, u, hs]; linarith
    · simp only [m, u, h, ne_eq, not_false_eq_true, decide_true, ite_true, ite_false]
      rcases lt_or_gt_of_ne h with h | h
      · rw [ite_eq_left h.le, ite_eq_left h]; exact le_of_eq (by field_simp; ring)
      · rw [ite_eq_right (by omega : ¬ i ≤ k), ite_eq_right (by omega : ¬ i < k)]; linarith
  · have h1 := two_earn r s false n x
    simp only [ne_eq, not_true_eq_false, decide_false]
    rw [two_best hsr.le, h1]; simp [hs]; ring

/-! ### Errors beside the factor -/

/-- `Fits` but for `e` at each act. -/
structure Near (L : Life H A O) (Φ U : ℕ → H → ℝ) (κ e : ℝ) (π : ℕ → H → A) : Prop where
  last : ∀ h, U 0 h = 0
  below : ∀ n h a, drop L U n h a ≤ price L Φ n h a + e
  pays : ∀ n h, price L Φ n h (π n h) ≤ κ * drop L U n h (π n h) + e

/-- What `b` adds up to in the mean, over the life of `π`. -/
noncomputable def toll (L : Life H A O) (b : ℕ → H → A → ℝ) (π : ℕ → H → A) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => b n h (π n h) + ∑ o, L.p h (π n h) o * toll L b π n (L.next h (π n h) o)

lemma toll_const (π : ℕ → H → A) : ∀ n h, toll L (fun _ _ _ => e) π n h = n * e
  | 0, _ => by simp [toll]
  | n + 1, h => by simp only [toll, toll_const π n]; rw [← sum_mul, L.one]; push_cast; ring

lemma earn_le_toll {b : ℕ → H → A → ℝ} (h0 : ∀ x, Φ 0 x = 0) (σ : ℕ → H → A) (h : ∀ n x, -b n x (σ n x) ≤ price L Φ n x (σ n x)) : ∀ n x, earn L σ n x ≤ Φ n x + toll L b σ n x
  | 0, x => by simp [earn, h0, toll]
  | n + 1, x => by
    have h1 := h n x
    have h2 : earn L σ (n + 1) x ≤ ∑ o, L.p x (σ n x) o * (L.pay x (σ n x) o + (Φ n (L.next x (σ n x) o) + toll L b σ n (L.next x (σ n x) o))) :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (earn_le_toll h0 σ h n _)) (L.nn _ _ _)
    simp only [← add_assoc] at h2
    simp only [mul_add (L.p _ _ _) (_ + _) (toll _ _ _ _ _), sum_add_distrib] at h2
    unfold price at h1; simp only [toll]; linarith

lemma earn_ge_toll {b : ℕ → H → A → ℝ} (h0 : ∀ x, Φ 0 x = 0) (hU : ∀ x, U 0 x = 0) (h : ∀ n x, price L Φ n x (π n x) ≤ κ * drop L U n x (π n x) + b n x (π n x)) : ∀ n x, Φ n x - κ * U n x - toll L b π n x ≤ earn L π n x
  | 0, x => by simp [h0, hU, earn, toll]
  | n + 1, x => by
    have h1 := h n x
    have h2 : ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + (Φ n (L.next x (π n x) o) - κ * U n (L.next x (π n x) o) - toll L b π n (L.next x (π n x) o))) ≤ earn L π (n + 1) x :=
      sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (add_le_add le_rfl (earn_ge_toll h0 hU h n _)) (L.nn _ _ _)
    have h3 : ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + (Φ n (L.next x (π n x) o) - κ * U n (L.next x (π n x) o) - toll L b π n (L.next x (π n x) o))) =
        ∑ o, L.p x (π n x) o * (L.pay x (π n x) o + Φ n (L.next x (π n x) o)) - κ * ∑ o, L.p x (π n x) o * U n (L.next x (π n x) o) - ∑ o, L.p x (π n x) o * toll L b π n (L.next x (π n x) o) := by
      rw [mul_sum, ← sum_sub_distrib, ← sum_sub_distrib]; exact sum_congr rfl fun o _ => by ring
    unfold price drop at h1; simp only [toll]; linarith

/-- **One rung with errors, each where it is met**: `below` is needed only along the life of the agent one is held against, `pays` only along one's own. `Φ` needn't be above anything. -/
theorem tolls {b d : ℕ → H → A → ℝ} (h0 : ∀ x, Φ 0 x = 0) (hU : ∀ x, U 0 x = 0) (σ : ℕ → H → A) (hb : ∀ n x, drop L U n x (σ n x) ≤ price L Φ n x (σ n x) + b n x (σ n x))
    (hd : ∀ n x, price L Φ n x (π n x) ≤ κ * drop L U n x (π n x) + d n x (π n x)) (n x) : earn L σ n x - earn L π n x ≤ (κ - 1) * U n x + toll L b σ n x + toll L d π n x := by
  have h1 := earn_ge_toll h0 hU hd n x
  have h2 := earn_le_toll (L := L) (b := b) (Φ := fun n x => Φ n x - U n x) (fun x => by simp [h0, hU]) σ (fun n x => by rw [price_sub]; linarith [hb n x]) n x
  linarith

/-- **The ladder with an error `e` at every act of every rung.** -/
theorem slip [Fintype A] [Nonempty A] {U : ℕ → ℕ → H → ℝ} {π : ℕ → ℕ → H → A} (hκ : 1 ≤ κ) (he : 0 ≤ e) (hΦ : Top L Φ) (h : ∀ k, Near L (after Φ U k) (U k) κ e (π k)) (k n x) :
    |after Φ U k n x - best L n x| ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) + n * e ∧ best L n x - earn L (π k) n x ≤ (κ - 1) * ((1 - 1 / κ) ^ k * (Φ n x - best L n x)) + 2 * κ * (n * e) := by
  have k0 : 0 < κ := by linarith
  have q0 : 0 ≤ 1 - 1 / κ := sub_nonneg.2 ((div_le_one k0).2 hκ)
  have ne : 0 ≤ n * e := by positivity
  obtain ⟨σ, hσ⟩ := best_met (L := L)
  have z : ∀ k x, after Φ U k 0 x = 0 := fun k x => by
    induction k with
    | zero => exact hΦ.1 x
    | succ k ih => simp [after, ih, (h k).last]
  have low : ∀ k, best L n x ≤ after Φ U k n x + n * e := fun k => by
    rw [← hσ, ← toll_const (L := L) σ n x]
    refine earn_le_toll (z k) σ (fun n x => ?_) n x
    rcases k with _ | k
    · have := hΦ.2 n x (σ n x); simp only [after]; linarith
    · have := (h k).below n x (σ n x); simp only [after]; rw [price_sub]; linarith
  have up : ∀ k, after Φ U k n x - κ * U k n x - n * e ≤ earn L (π k) n x := fun k => by
    rw [← toll_const (L := L) (π k) n x]; exact earn_ge_toll (z k) (h k).last (h k).pays n x
  have hk : ∀ k, after Φ U k n x - best L n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) + n * e := fun k => by
    induction k with
    | zero => simp [after]; exact ne
    | succ k ih =>
      have h1 := (up k).trans (earn_le best_top (π k) n x)
      have h3 : (after Φ U k n x - best L n x - n * e) / κ ≤ U k n x := (div_le_iff₀ k0).2 (by linarith)
      have h4 := mul_le_mul_of_nonneg_left ih q0
      have h5 : (1 - 1 / κ) * (after Φ U k n x - best L n x) + n * e / κ = after Φ U k n x - best L n x - (after Φ U k n x - best L n x - n * e) / κ := by ring
      have h6 : (1 - 1 / κ) * ((1 - 1 / κ) ^ k * (Φ n x - best L n x) + n * e) + n * e / κ = (1 - 1 / κ) ^ (k + 1) * (Φ n x - best L n x) + n * e := by ring
      simp only [after]; linarith
  have g : 0 ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) := mul_nonneg (pow_nonneg q0 k) (sub_nonneg.2 (best_le hΦ n x))
  refine ⟨abs_le.2 ⟨by linarith [low k], hk k⟩, ?_⟩
  have h1 := up k
  have h2 := low (k + 1)
  simp only [after] at h2
  have h3 : U k n x ≤ (1 - 1 / κ) ^ k * (Φ n x - best L n x) + 2 * (n * e) := by linarith [hk k]
  have h4 := mul_le_mul_of_nonneg_left (hk k) (by linarith : 0 ≤ κ - 1)
  have h5 := mul_le_mul_of_nonneg_left (by linarith : U k n x ≤ after Φ U k n x - best L n x + n * e) k0.le
  linarith

/-- An exact critic, a piece that is nothing, an act dearer by `e` each time: `n e` is lost. -/
theorem slip_needed (he : 0 ≤ e) (r : ℝ) : Near (two r (r - e)) (best (two r (r - e))) (fun _ _ => 0) κ e (fun _ _ => false) ∧ ∀ n x, best (two r (r - e)) n x - earn (two r (r - e)) (fun _ _ => false) n x = n * e := by
  have hb : best (two r (r - e)) = fun (n : ℕ) _ => (n : ℝ) * r := by funext n x; exact two_best (by linarith) n x
  have hd : ∀ n x a, drop (two r (r - e)) (fun _ _ => 0) n x a = 0 := fun n x a => by simp [drop]
  refine ⟨⟨fun _ => rfl, fun n x a => ?_, fun n x => ?_⟩, fun n x => ?_⟩
  · rw [hd, hb, two_price]; cases a <;> simp <;> linarith
  · rw [hd, hb, two_price]; simp
  · rw [hb, two_earn]; simp; ring

/-! ### What one's own life doesn't show -/

/-- The first critic is right, `n` acts at pay 1. The piece `n` is wrong only at the act never taken. The agent pays all of it (`κ = 1`), the critic it is left with has no error at any act it takes, and it earns nothing where 1 an act was to be had. -/
theorem unseen : let L := two 1 0
    Top L (fun n _ => n * 1) ∧ (∀ n x, price L (fun n _ => n * 1) n x false = drop L (fun n _ => n * 1) n x false) ∧ (∀ n x, price L (fun n _ => n * 1 - n * 1) n x false = 0) ∧
      ∀ n x, best L n x - earn L (fun _ _ => false) n x = n := by
  refine ⟨start fun _ a _ => by cases a <;> simp [two], fun n x => by rw [two_price, two_drop]; simp, fun n x => ?_, fun n x => by rw [two_best zero_le_one, two_earn]; simp⟩
  rw [price_sub (Φ := fun n _ => n * 1) (U := fun n _ => n * 1), two_price, two_drop]; simp
end Checks
end Ladder
end Bamdp

#print axioms Bamdp.Ladder.Checks.between
#print axioms Bamdp.Ladder.Checks.always
#print axioms Bamdp.Ladder.Checks.tight
#print axioms Bamdp.Ladder.Checks.tolls
#print axioms Bamdp.Ladder.Checks.slip
#print axioms Bamdp.Ladder.Checks.slip_needed
#print axioms Bamdp.Ladder.Checks.unseen
