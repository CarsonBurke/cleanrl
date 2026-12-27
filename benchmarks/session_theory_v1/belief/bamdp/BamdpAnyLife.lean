import BamdpLessToLearn

/-!
# A whole life under any use, with little noise costing its log

`BamdpLessToLearn` had the parts; here they are one theorem, over all lives of `T` drawn departures. The act at turn `t` is `m t + w t`: use `m t` is ANY act that goes by the draws before it (`ByPast`), `w t` is drawn afresh, evenly, with mean nought and covariance `u 1`. `left` is the doubt summed over the `D` ways, `l` what is known of each at birth (noise 1).

* `turn`: at a turn where no departure would show more than half the noise, doubt falls in the mean by `u X² / (1.5 D)`. `odd_few`: the other turns are, in the mean, at most `3 |S| D log (1 + τ / (l D))`, `|S|` being how many departures there are to draw from.
* `still`: after `τ` turns the mean doubt is at most `(6 D / u + 6 |S| (D / l) nats) / τ`, `nats = D log (1 + τ / (l D))`. `whole`: the same summed over a life.
* `life`: with departures along one way or its opposite, `|S| = 2 D`, price `a / 2` on their square and `u` fit to `T`, prices and doubt over the life come to at most `2 D √(3 a T (1 + log T)) + D / l + 12 (D² / l) nats (1 + log T)`.

**Reading.** Steady small departures settle the doubt at this rate whatever the acts of use do. For noise `v` and doubt `X₀` in each way at birth, set `l = v / X₀` and multiply doubt by `v`: `still` reads `(6 D v / u + 12 D² X₀ nats) / τ` (by hand), so as `v` falls the first term falls and the other grows by its log only. The log terms are large where little is known at birth, so the bound says something only for lives long enough.

## Limits

* An upper side, for a `u` that was fit to the length. Not how an agent comes to its `u`, nor that it is best.
* Counted is doubt and the price of the departures. What is lost by use leaning off its best isn't, nor is how doubt turns into loss (put at 1 for 1).
* `short`: every act at most 1 long, so `u D` at most about 1: with `life`'s `u` the life must be at least of the order `D² log T / a`.
* `ByPast` speaks of draws only. Use goes by news too: hold the hidden part and the noise fixed, then use goes by the draws alone, and the bound holds for each such holding (by hand).
* Doubt as for normal noise and prior, linear, the same joint of `D` ways all life long.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace AnyLife
open ShapeConvex Drawn LessToLearn CheapForecast

variable {d S : Type*} [Fintype d] [DecidableEq d] [Fintype S] [DecidableEq S] {T : ℕ}

/-! ## Lives of draws -/

/-- The mean over all lives of `T` even draws from `S`. -/
noncomputable def mean (f : (Fin T → S) → ℝ) : ℝ := ∑ ω, (Fintype.card (Fin T → S) : ℝ)⁻¹ * f ω

lemma mean_mono {f g : (Fin T → S) → ℝ} (h : ∀ ω, f ω ≤ g ω) : mean f ≤ mean g :=
  sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h ω) (by positivity)

/-- Drawing turn `t` once more changes no mean. -/
lemma redraw [Nonempty S] (t : Fin T) (f : (Fin T → S) → ℝ) : mean (fun ω => (Fintype.card S : ℝ)⁻¹ * ∑ s, f (Function.update ω t s)) = mean f := by
  have c : (Fintype.card S : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  let e : (Fin T → S) × S ≃ (Fin T → S) × S :=
    { toFun := fun q => (Function.update q.1 t q.2, q.1 t)
      invFun := fun q => (Function.update q.1 t q.2, q.1 t)
      left_inv := fun q => by simp
      right_inv := fun q => by simp }
  have h : ∑ ω, ∑ s, f (Function.update ω t s) = Fintype.card S * ∑ ω, f ω := by
    have h1 := Equiv.sum_comp e fun q => f q.1
    rw [Fintype.sum_prod_type, Fintype.sum_prod_type] at h1
    simp only [sum_const, card_univ, nsmul_eq_mul, ← mul_sum] at h1
    exact h1
  unfold mean
  rw [← mul_sum, ← mul_sum, ← mul_sum, h, ← mul_assoc (Fintype.card S : ℝ)⁻¹, inv_mul_cancel₀ c, one_mul]

/-- A use that goes by the draws before it only. -/
def ByPast (m : ℕ → (Fin T → S) → d → ℝ) : Prop := ∀ t ω ω', (∀ i : Fin T, (i : ℕ) < t → ω i = ω' i) → m t ω = m t ω'

/-- The act: use, and the departure drawn. -/
def act (m : ℕ → (Fin T → S) → d → ℝ) (w : S → d → ℝ) (ω : Fin T → S) (t : ℕ) : d → ℝ := m t ω + if h : t < T then w (ω ⟨t, h⟩) else 0

variable {m : ℕ → (Fin T → S) → d → ℝ} {w : S → d → ℝ} {l u : ℝ}

lemma same_past (hm : ByPast m) {t : ℕ} (h : t < T) (ω : Fin T → S) (s : S) : info l (act m w (Function.update ω ⟨t, h⟩ s)) t = info l (act m w ω) t := by
  unfold info
  congr 1
  refine sum_congr rfl fun r hr => ?_
  have hr := mem_range.1 hr
  have e : act m w (Function.update ω ⟨t, h⟩ s) r = act m w ω r := by
    unfold act
    rw [hm r (Function.update ω ⟨t, h⟩ s) ω fun i hi => Function.update_of_ne (fun q => by rw [q] at hi; simp at hi; omega) _ _]
    congr 1
    split_ifs with g
    · rw [Function.update_of_ne]; intro q; simp at q; omega
    · rfl
  rw [e]

lemma act_drawn (hm : ByPast m) {t : ℕ} (h : t < T) (ω : Fin T → S) (s : S) : act m w (Function.update ω ⟨t, h⟩ s) t = m t ω + w s := by
  unfold act
  rw [dite_eq_left h, Function.update_self, hm t (Function.update ω ⟨t, h⟩ s) ω fun i hi => Function.update_of_ne (fun q => by rw [q] at hi; simp at hi) _ _]

/-- Some departure would show much here. -/
def Odd (l : ℝ) (m : ℕ → (Fin T → S) → d → ℝ) (w : S → d → ℝ) (t : ℕ) (ω : Fin T → S) : Prop := ∃ s, 1 / 2 ≤ ih (info l (act m w ω) t) (m t ω + w s)

/-- What is left to learn before turn `t`. -/
noncomputable def left (l : ℝ) (m : ℕ → (Fin T → S) → d → ℝ) (w : S → d → ℝ) (t : ℕ) (ω : Fin T → S) : ℝ := total (info l (act m w ω) t)

lemma total_nonneg {R : Matrix d d ℝ} (hR : R.PosDef) : 0 ≤ total R := sum_nonneg fun _ _ => ih_nonneg hR _

lemma total_one {R : Matrix d d ℝ} (hR : R.PosDef) (a : d → ℝ) : total (R + one a) ≤ total R :=
  sum_le_sum fun i _ => ih_anti hR (hR.add_posSemidef (one_pos a)) (fun x => by rw [add_mulVec, dotProduct_add, one_form]; nlinarith [sq_nonneg (a ⬝ᵥ x)]) _

lemma left_first (l0 : 0 < l) (ω : Fin T → S) : left l m w 0 ω = Fintype.card d / l := by
  have e : (l • (1 : Matrix d d ℝ))⁻¹ = l⁻¹ • 1 := by
    apply inv_eq_right_inv; rw [smul_mul_smul_comm, mul_inv_cancel₀ l0.ne']; simp
  simp [left, total, doubt, info, e, div_eq_mul_inv]

lemma left_step (l0 : 0 < l) (ω : Fin T → S) (t : ℕ) : left l m w (t + 1) ω ≤ left l m w t ω := by
  unfold left; rw [info_succ]; exact total_one (info_pos l0 t) _

lemma left_le (l0 : 0 < l) (ω : Fin T → S) (t : ℕ) : left l m w t ω ≤ Fintype.card d / l := by
  rw [← left_first (m := m) (w := w) l0 ω]
  exact antitone_nat_of_succ_le (f := fun t => left l m w t ω) (left_step l0 ω) (Nat.zero_le t)

open Classical in
/-- **One turn of a life.** -/
lemma turn [Nonempty d] [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (nought : ∑ s, w s = 0) (u0 : 0 ≤ u) (shape : ∑ s, (Fintype.card S : ℝ)⁻¹ • one (w s) = u • (1 : Matrix d d ℝ)) {t : ℕ} (h : t < T) :
    mean (left l m w (t + 1)) ≤ mean (left l m w t) - u / (Fintype.card d * (1 + 1 / 2)) * mean (fun ω => if Odd l m w t ω then 0 else left l m w t ω ^ 2) := by
  have c : (Fintype.card S : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [← redraw ⟨t, h⟩ (left l m w (t + 1))]
  have e : mean (left l m w t) - u / (Fintype.card d * (1 + 1 / 2)) * mean (fun ω => if Odd l m w t ω then 0 else left l m w t ω ^ 2)
      = mean fun ω => left l m w t ω - u / (Fintype.card d * (1 + 1 / 2)) * if Odd l m w t ω then 0 else left l m w t ω ^ 2 := by
    unfold mean; rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun _ _ => by ring
  rw [e]
  refine mean_mono fun ω => ?_
  have G := info_pos (φ := act m w ω) l0 t
  have e1 : ∀ s, left l m w (t + 1) (Function.update ω ⟨t, h⟩ s) = total (info l (act m w ω) t + one (m t ω + w s)) := fun s => by
    unfold left; rw [info_succ, same_past hm h, act_drawn hm h]; rfl
  simp only [e1]
  rw [mul_sum]
  have p1 : ∑ _s : S, (Fintype.card S : ℝ)⁻¹ = 1 := by simp [c]
  split_ifs with o
  · rw [mul_zero, sub_zero]
    calc _ ≤ ∑ _s : S, (Fintype.card S : ℝ)⁻¹ * left l m w t ω := sum_le_sum fun s _ => mul_le_mul_of_nonneg_left (total_one G _) (by positivity)
      _ = _ := by rw [← sum_mul, p1, one_mul]
  · refine all_ways G p1 (fun _ => by positivity) (m t ω) (by rw [← smul_sum, nought, smul_zero]) u0 shape (by norm_num) fun y => ?_
    rw [← shape, sum_mulVec, dotProduct_sum, mul_sum]
    refine sum_le_sum fun s _ => ?_
    rw [smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]
    have q : doubt (info l (act m w ω) t) (m t ω + w s) ≤ 1 / 2 := by
      by_contra g; exact o ⟨s, (not_le.1 g).le⟩
    have := mul_le_mul_of_nonneg_left q (mul_nonneg (by positivity : 0 ≤ (Fintype.card S : ℝ)⁻¹) (sq_nonneg (w s ⬝ᵥ y)))
    linarith

open Classical in
/-- **Odd turns are few**, use whatever acts. -/
lemma odd_few [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (short : ∀ ω t, act m w ω t ⬝ᵥ act m w ω t ≤ 1) {τ : ℕ} (hτ : τ ≤ T) :
    ∑ t ∈ range τ, mean (fun ω => if Odd l m w t ω then 1 else 0) ≤ Fintype.card S * (3 * nats d l τ) := by
  have c : (0 : ℝ) < Fintype.card S := by exact_mod_cast Fintype.card_pos
  let hit : ℕ → (Fin T → S) → ℝ := fun t ω => if 1 / 2 ≤ ih (info l (act m w ω) t) (act m w ω t) then 1 else 0
  have one_turn : ∀ t ∈ range τ, mean (fun ω => if Odd l m w t ω then 1 else 0) ≤ Fintype.card S * mean (hit t) := fun t ht => by
    have h : t < T := (mem_range.1 ht).trans_le hτ
    rw [← redraw ⟨t, h⟩ (hit t)]
    unfold mean; rw [mul_sum]
    refine sum_le_sum fun ω _ => ?_
    rw [mul_left_comm]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [← mul_assoc, mul_inv_cancel₀ c.ne', one_mul]
    have nn : ∀ s, 0 ≤ hit t (Function.update ω ⟨t, h⟩ s) := fun s => by simp only [hit]; split_ifs <;> norm_num
    beta_reduce
    split_ifs with o
    · obtain ⟨s, hs⟩ := o
      refine le_trans ?_ (single_le_sum (fun s _ => nn s) (mem_univ s))
      simp only [hit]; rw [same_past hm h, act_drawn hm h, ite_eq_left hs]
    · exact sum_nonneg fun s _ => nn s
  refine (sum_le_sum one_turn).trans ?_
  rw [← mul_sum]
  refine mul_le_mul_of_nonneg_left ?_ c.le
  have e : ∑ t ∈ range τ, mean (hit t) = mean fun ω => ∑ t ∈ range τ, hit t ω := by
    unfold mean; rw [sum_comm]; exact sum_congr rfl fun _ _ => by rw [mul_sum]
  have n : (0 : ℝ) < Fintype.card (Fin T → S) := by exact_mod_cast Fintype.card_pos
  rw [e]
  calc _ ≤ mean fun _ : Fin T → S => 3 * nats d l τ := mean_mono fun ω => by
        have := rarely l0 (short ω) τ
        simpa [hit] using this
    _ = _ := by unfold mean; rw [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ n.ne', one_mul]

/-- **What is left to learn, whatever use does.** -/
theorem still [Nonempty d] [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (nought : ∑ s, w s = 0) (u0 : 0 < u) (shape : ∑ s, (Fintype.card S : ℝ)⁻¹ • one (w s) = u • (1 : Matrix d d ℝ))
    (short : ∀ ω t, act m w ω t ⬝ᵥ act m w ω t ≤ 1) {τ : ℕ} (h0 : 0 < τ) (hτ : τ ≤ T) :
    mean (left l m w τ) ≤ (6 * Fintype.card d / u + 6 * Fintype.card S * (Fintype.card d / l) * nats d l τ) / τ := by
  classical
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have n : (Fintype.card (Fin T → S) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have h := falls (p := fun _ : Fin T → S => (Fintype.card (Fin T → S) : ℝ)⁻¹) (fun _ => by positivity) (by simp only [sum_const, card_univ, nsmul_eq_mul]; exact mul_inv_cancel₀ n)
    (X := left l m w) (fun t ω => total_nonneg (info_pos l0 t)) (fun t ω => left_le l0 ω t) (k := u / (Fintype.card d * (1 + 1 / 2))) (by positivity) (Odd l m w) h0
    (fun t ht => turn l0 hm nought u0.le shape (ht.trans_le hτ)) (odd_few l0 hm short hτ)
  refine h.trans (le_of_eq ?_)
  congr 1
  field_simp
  ring

/-! ## A whole life -/

lemma logs (n : ℕ) : ∑ t ∈ range n, (1 : ℝ) / (t + 1) ≤ 1 + Real.log n := by
  induction n with
  | zero => simp
  | succ n ih =>
    rcases n.eq_zero_or_pos with e | n0
    · subst e; simp
    · have q : (0 : ℝ) < n := by exact_mod_cast n0
      rw [sum_range_succ]
      have h := Real.one_sub_inv_le_log_of_pos (show (0 : ℝ) < (n + 1) / n by positivity)
      rw [Real.log_div (by positivity) q.ne'] at h
      have e : 1 - (((n : ℝ) + 1) / n)⁻¹ = 1 / (n + 1) := by field_simp; ring
      rw [e] at h; push_cast; linarith

lemma nats_mono [Nonempty d] (l0 : 0 < l) {r n : ℕ} (h : r ≤ n) : nats d l r ≤ nats d l n := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  unfold nats
  refine mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) ?_) D0.le
  have : (r : ℝ) ≤ n := by exact_mod_cast h
  gcongr

/-- **All the doubt of a life.** -/
theorem whole [Nonempty d] [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (nought : ∑ s, w s = 0) (u0 : 0 < u) (shape : ∑ s, (Fintype.card S : ℝ)⁻¹ • one (w s) = u • (1 : Matrix d d ℝ))
    (short : ∀ ω t, act m w ω t ⬝ᵥ act m w ω t ≤ 1) :
    ∑ t ∈ range T, mean (left l m w t) ≤ Fintype.card d / l + (6 * Fintype.card d / u + 6 * Fintype.card S * (Fintype.card d / l) * nats d l T) * (1 + Real.log T) := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have n : (Fintype.card (Fin T → S) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have N0 : 0 ≤ nats d l T := by
    refine mul_nonneg D0.le (Real.log_nonneg ?_)
    have : (0 : ℝ) ≤ T / (l * Fintype.card d) := by positivity
    linarith
  set C := 6 * Fintype.card d / u + 6 * Fintype.card S * (Fintype.card d / l) * nats d l T
  have C0 : 0 ≤ C := add_nonneg (by positivity) (mul_nonneg (by positivity) N0)
  have first : mean (left l m w 0) = Fintype.card d / l := by
    unfold mean; simp only [left_first l0]; rw [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ n, one_mul]
  have each : ∀ t ∈ range T, mean (left l m w (t + 1)) ≤ C * (1 / (t + 1)) := fun t ht => by
    have ht := mem_range.1 ht
    refine (still l0 hm nought u0 shape short (Nat.succ_pos t) ht).trans ?_
    rw [mul_one_div]; push_cast
    refine div_le_div_of_nonneg_right ?_ (by positivity)
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left (nats_mono l0 ht) (by positivity))
  have pos : 0 ≤ mean (left l m w T) := sum_nonneg fun ω _ => mul_nonneg (by positivity) (total_nonneg (info_pos l0 T))
  have h := sum_range_succ (fun t => mean (left l m w t)) T
  rw [sum_range_succ', first] at h
  have h2 := sum_le_sum each
  rw [← mul_sum] at h2
  have h3 := mul_le_mul_of_nonneg_left (logs T) C0
  linarith

/-- Along one of the ways, to one side or the other, evenly: mean square `u` each way. -/
noncomputable def side (d : Type*) [Fintype d] [DecidableEq d] (u : ℝ) (s : d × Bool) : d → ℝ := ((if s.2 then 1 else -1) * √(u * Fintype.card d)) • Pi.single s.1 1

lemma side_nought (u : ℝ) : ∑ s, side d u s = 0 := by
  rw [Fintype.sum_prod_type]; refine sum_eq_zero fun i _ => ?_
  simp [side]

lemma side_shape [Nonempty d] (u0 : 0 ≤ u) : ∑ s, (Fintype.card (d × Bool) : ℝ)⁻¹ • one (side d u s) = u • (1 : Matrix d d ℝ) := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have q := Real.mul_self_sqrt (mul_nonneg u0 D0.le)
  rw [← smul_sum, Fintype.sum_prod_type]
  ext i j
  rw [Matrix.smul_apply, Matrix.sum_apply]
  simp only [Fintype.sum_bool, Matrix.add_apply, Matrix.smul_apply, Matrix.one_apply, Drawn.one, side, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, Pi.single_apply, Fintype.card_prod, Fintype.card_bool]
  rw [sum_eq_single i (fun b _ h => by simp [h.symm]) (by simp)]
  by_cases e : j = i
  · subst e; simp only [ite_true]; push_cast; field_simp; simp
    rw [mul_pow, Real.sq_sqrt D0.le, Real.sq_sqrt u0]; ring
  · simp [e, Ne.symm e]

lemma side_long (u0 : 0 ≤ u) (s : d × Bool) : side d u s ⬝ᵥ side d u s = u * Fintype.card d := by
  have q := Real.mul_self_sqrt (mul_nonneg u0 (Nat.cast_nonneg (Fintype.card d)))
  unfold side
  rw [smul_dotProduct, dotProduct_smul]
  simp only [single_dotProduct, Pi.single_eq_same, smul_eq_mul, mul_one]
  split_ifs <;> nlinarith

/-- **A whole life, prices and doubt together**, `u` fit to its length. -/
theorem life [Nonempty d] (l0 : 0 < l) {a : ℝ} (a0 : 0 < a) (T0 : 0 < T) {m : ℕ → (Fin T → d × Bool) → d → ℝ} (hm : ByPast m) {u : ℝ} (hu : u = √(12 * (1 + Real.log T) / (a * T)))
    (short : ∀ ω t, act m (side d u) ω t ⬝ᵥ act m (side d u) ω t ≤ 1) :
    ∑ t ∈ range T, (a / 2 * (u * Fintype.card d) + mean (left l m (side d u) t))
      ≤ 2 * Fintype.card d * √(3 * a * T * (1 + Real.log T)) + Fintype.card d / l + 12 * Fintype.card d ^ 2 / l * nats d l T * (1 + Real.log T) := by
  have t0 : (0 : ℝ) < T := by exact_mod_cast T0
  have L0 : 0 < 1 + Real.log T := by have := Real.log_natCast_nonneg T; linarith
  set L := 1 + Real.log T
  have u0 : 0 < u := by rw [hu]; positivity
  have uu : u ^ 2 * (a * T) = 12 * L := by rw [hu, Real.sq_sqrt (by positivity)]; field_simp
  have h := whole l0 hm (side_nought u) u0 (side_shape u0.le) short
  have r : √(3 * a * T * L) = a * T * u / 2 := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; nlinarith [uu]
  have r2 : 6 * Fintype.card d / u * L = Fintype.card d * (a * T * u / 2) := by
    field_simp; nlinarith [uu]
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, r]
  rw [Fintype.card_prod, Fintype.card_bool] at h
  push_cast at h
  rw [add_mul, r2] at h
  have e : 6 * ((Fintype.card d : ℝ) * 2) * (Fintype.card d / l) * nats d l T * L = 12 * Fintype.card d ^ 2 / l * nats d l T * L := by ring
  rw [e] at h
  linarith

end AnyLife
end Bamdp
#print axioms Bamdp.AnyLife.still
#print axioms Bamdp.AnyLife.whole
#print axioms Bamdp.AnyLife.life
