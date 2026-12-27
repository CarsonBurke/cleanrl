import BamdpCheapForecast
import BamdpDrawn

/-!
# An act that shows much leaves less to be shown

`BamdpAnyUse` sets what an act shows beside what was known at BIRTH, and so says little where noise is small. Here it is set beside what is known at THAT turn, `R`. Use is any `m` fixed by what came before, the departure `w` has mean nought and covariance `U`, the act is `a = m + w`.

* `step`: one turn takes off the doubt about `x`, in the mean, at least `y ⬝ U y / (1 + δ)`, `y = R⁻¹ x`: what the departure alone would show, over `1 + δ`. `δ` is how much the whole act shows beside `R`: at most `sup (a ⬝ R⁻¹ a)`.
* `all_ways`: for a departure with `U = u 1` the doubt summed over `D` ways, `X`, falls in the mean by at least `u X² / (D (1 + δ))`.
* `rarely`: on EVERY path, the turns at which an act shows more than half of the noise, `a ⬝ R⁻¹ a ≥ 1 / 2`, are at most `3 D log (1 + T / (l D))` in `T` turns, acts being at most 1 long. So less noise, which comes in as smaller `l`, costs only its log.
* `falls`: let doubt never rise, and fall in the mean by `k X²` at the turns before `τ` that aren't `odd`, and let odd turns before `τ` come at most `B` times in the mean. Then after `τ` turns the mean doubt is at most `(4 / k + 2 X₀ B) / τ`.

**Reading.** Joined in `BamdpAnyLife`, with noise 1 and `X₀` the doubt in all at birth: with a steady departure `u` the doubt after `τ` turns is at most of the order `(D / u + X₀ D² log (..)) / τ`. The part `X₀ D² log` doesn't fall with the noise, though the true doubt does, so beside the truth the bound loosens like 1 over the noise, and at most sizes `BamdpAnyUse` says more. Counting odd turns is what costs this. `BamdpFastThenSlow` goes from `all_ways` without counting, and is the one to use.

## Limits

* The parts are joined in `BamdpAnyLife`. Between them stands: a turn is odd if SOME departure at it would show much, and `rarely` counts those at which the act that was DRAWN did. For a departure drawn evenly from `± √(u D) eᵢ` an odd turn has a chance of at least `1 / (2 D)` to be counted, which puts a factor `2 D` on `B`.
* What it costs if use leans off its best isn't counted, nor is `u` found: this is an upper side for ANY steady departure, not how an agent comes to one.
* Doubt as for normal noise and prior, linear, noise 1.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LessToLearn
open ShapeConvex Drawn

variable {d Ω : Type*} [Fintype d] [DecidableEq d] [Fintype Ω]

/-- One look, any weight. -/
lemma read_one {R : Matrix d d ℝ} (hR : R.PosDef) (a x : d → ℝ) (r : ℝ) : doubt (R + one a) x ≤ doubt R x - 2 * r * (a ⬝ᵥ R⁻¹ *ᵥ x) + r ^ 2 * (1 + doubt R a) := by
  have hS : (R + one a).PosDef := hR.add_posSemidef (one_pos a)
  rw [← reached hS]
  set z := (R + one a)⁻¹ *ᵥ x
  have h1 := below hR (x - r • a) z
  have e1 : (x - r • a) ⬝ᵥ z = x ⬝ᵥ z - r * (a ⬝ᵥ z) := by rw [sub_dotProduct, smul_dotProduct, smul_eq_mul]
  have e2 : z ⬝ᵥ (R + one a) *ᵥ z = z ⬝ᵥ R *ᵥ z + (a ⬝ᵥ z) ^ 2 := by rw [add_mulVec, dotProduct_add, one_form]
  have e3 : doubt R (x - r • a) = doubt R x - 2 * r * (a ⬝ᵥ R⁻¹ *ᵥ x) + r ^ 2 * doubt R a := by
    have c := sym hR.inv x a
    unfold doubt
    rw [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, sub_dotProduct, dotProduct_smul, dotProduct_smul, smul_dotProduct, smul_dotProduct, c]
    simp only [smul_eq_mul]; ring
  rw [e1, e3] at h1
  rw [e2]
  nlinarith [sq_nonneg (r - a ⬝ᵥ z)]

/-- **One turn**, whatever the act of use `m`. -/
theorem step {R U : Matrix d d ℝ} (hR : R.PosDef) {p : Ω → ℝ} (p1 : ∑ o, p o = 1) (p0 : ∀ o, 0 ≤ p o) {w : Ω → d → ℝ} (m : d → ℝ) (nought : ∑ o, p o • w o = 0) (shape : ∑ o, p o • one (w o) = U)
    {δ : ℝ} (δ0 : 0 ≤ δ) (small : ∀ y, ∑ o, p o * ((w o ⬝ᵥ y) ^ 2 * doubt R (m + w o)) ≤ δ * (y ⬝ᵥ U *ᵥ y)) (x : d → ℝ) :
    ∑ o, p o * doubt (R + one (m + w o)) x ≤ doubt R x - (R⁻¹ *ᵥ x) ⬝ᵥ U *ᵥ (R⁻¹ *ᵥ x) / (1 + δ) := by
  set y := R⁻¹ *ᵥ x
  have c0 : 0 < 1 + δ := by linarith
  have sq : ∑ o, p o * (w o ⬝ᵥ y) ^ 2 = y ⬝ᵥ U *ᵥ y := by
    rw [← shape, sum_mulVec, dotProduct_sum]
    exact sum_congr rfl fun o _ => by rw [smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]
  have flat : ∑ o, p o * (w o ⬝ᵥ y) = 0 := by
    have : (∑ o, p o • w o) ⬝ᵥ y = 0 := by rw [nought, zero_dotProduct]
    rw [sum_dotProduct] at this
    simpa only [smul_dotProduct, smul_eq_mul] using this
  have h := sum_le_sum fun o (_ : o ∈ (univ : Finset Ω)) => mul_le_mul_of_nonneg_left (read_one hR (m + w o) x ((1 + δ)⁻¹ * (w o ⬝ᵥ y))) (p0 o)
  refine h.trans ?_
  have e : ∀ o, p o * (doubt R x - 2 * ((1 + δ)⁻¹ * (w o ⬝ᵥ y)) * ((m + w o) ⬝ᵥ y) + ((1 + δ)⁻¹ * (w o ⬝ᵥ y)) ^ 2 * (1 + doubt R (m + w o)))
      = p o * doubt R x - 2 * (1 + δ)⁻¹ * (m ⬝ᵥ y) * (p o * (w o ⬝ᵥ y)) - 2 * (1 + δ)⁻¹ * (p o * (w o ⬝ᵥ y) ^ 2) + (1 + δ)⁻¹ ^ 2 * (p o * (w o ⬝ᵥ y) ^ 2) + (1 + δ)⁻¹ ^ 2 * (p o * ((w o ⬝ᵥ y) ^ 2 * doubt R (m + w o))) := fun o => by
    rw [add_dotProduct]; ring
  rw [sum_congr rfl fun o _ => e o, sum_add_distrib, sum_add_distrib, sum_sub_distrib, sum_sub_distrib, ← sum_mul, p1, one_mul, ← mul_sum, ← mul_sum, ← mul_sum, ← mul_sum, flat, sq]
  have s := mul_le_mul_of_nonneg_left (small y) (sq_nonneg (1 + δ)⁻¹)
  have f : (1 + δ)⁻¹ ^ 2 * (y ⬝ᵥ U *ᵥ y) + (1 + δ)⁻¹ ^ 2 * (δ * (y ⬝ᵥ U *ᵥ y)) = y ⬝ᵥ U *ᵥ y / (1 + δ) := by field_simp
  have g : 2 * (1 + δ)⁻¹ * (y ⬝ᵥ U *ᵥ y) = 2 * (y ⬝ᵥ U *ᵥ y / (1 + δ)) := by field_simp
  rw [g]
  linarith

/-- The doubt in all ways together. -/
noncomputable def total (R : Matrix d d ℝ) : ℝ := ∑ i, doubt R (Pi.single i 1)

/-- **In all ways at once.** -/
theorem all_ways [Nonempty d] {R : Matrix d d ℝ} (hR : R.PosDef) {p : Ω → ℝ} (p1 : ∑ o, p o = 1) (p0 : ∀ o, 0 ≤ p o) {w : Ω → d → ℝ} (m : d → ℝ) (nought : ∑ o, p o • w o = 0) {u : ℝ} (u0 : 0 ≤ u) (shape : ∑ o, p o • one (w o) = u • (1 : Matrix d d ℝ))
    {δ : ℝ} (δ0 : 0 ≤ δ) (small : ∀ y, ∑ o, p o * ((w o ⬝ᵥ y) ^ 2 * doubt R (m + w o)) ≤ δ * (y ⬝ᵥ (u • (1 : Matrix d d ℝ)) *ᵥ y)) :
    ∑ o, p o * total (R + one (m + w o)) ≤ total R - u / (Fintype.card d * (1 + δ)) * total R ^ 2 := by
  have c0 : 0 < 1 + δ := by linarith
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have h := sum_le_sum fun i (_ : i ∈ (univ : Finset d)) => step hR p1 p0 m nought shape δ0 small (Pi.single i 1)
  have e : ∑ o, p o * total (R + one (m + w o)) = ∑ i, ∑ o, p o * doubt (R + one (m + w o)) (Pi.single i 1) := by
    simp only [total, mul_sum]; exact sum_comm
  rw [e]
  refine h.trans ?_
  rw [sum_sub_distrib]
  refine sub_le_sub_left ?_ _
  have big : ∀ i, doubt R (Pi.single i 1) ^ 2 ≤ (R⁻¹ *ᵥ Pi.single i 1) ⬝ᵥ (R⁻¹ *ᵥ Pi.single i 1) := fun i => by
    have : doubt R (Pi.single i 1) = (R⁻¹ *ᵥ Pi.single i 1) i := by unfold doubt; simp
    rw [this, dotProduct]
    simpa [pow_two] using single_le_sum (f := fun j => (R⁻¹ *ᵥ Pi.single i 1) j * (R⁻¹ *ᵥ Pi.single i 1) j) (fun j _ => mul_self_nonneg _) (mem_univ i)
  have cs := sum_mul_sq_le_sq_mul_sq (univ : Finset d) (fun _ => (1 : ℝ)) fun i => doubt R (Pi.single i 1)
  simp only [one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at cs
  have form : ∀ i, (R⁻¹ *ᵥ Pi.single i 1) ⬝ᵥ (u • (1 : Matrix d d ℝ)) *ᵥ (R⁻¹ *ᵥ Pi.single i 1) = u * ((R⁻¹ *ᵥ Pi.single i 1) ⬝ᵥ (R⁻¹ *ᵥ Pi.single i 1)) := fun i => by
    rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
  simp only [form]
  rw [← sum_div, ← mul_sum, div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) c0]
  have h2 : total R ^ 2 ≤ Fintype.card d * ∑ i, (R⁻¹ *ᵥ Pi.single i 1) ⬝ᵥ (R⁻¹ *ᵥ Pi.single i 1) := cs.trans (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => big i) D0.le)
  have := mul_le_mul_of_nonneg_left h2 (mul_nonneg u0 c0.le)
  linarith

/-! ## How often an act can show much -/

open Classical in
/-- **Rarely, on every path.** -/
theorem rarely {l : ℝ} (l0 : 0 < l) {a : ℕ → d → ℝ} (short : ∀ t, a t ⬝ᵥ a t ≤ 1) (T : ℕ) :
    (#{t ∈ range T | 1 / 2 ≤ CheapForecast.ih (CheapForecast.info l a t) (a t)} : ℝ) ≤ 3 * CheapForecast.nats d l T := by
  have each : ∀ t, 1 / 2 ≤ CheapForecast.ih (CheapForecast.info l a t) (a t) → 1 / 3 ≤ CheapForecast.novel l a t := fun t ht => by
    set q := CheapForecast.ih (CheapForecast.info l a t) (a t) with hq
    have G0 := CheapForecast.info_pos (φ := a) l0 t
    have G1 := CheapForecast.info_pos (φ := a) l0 (t + 1)
    have h := CheapForecast.gain G1 ((1 + q)⁻¹ • (CheapForecast.info l a t)⁻¹ *ᵥ a t) (a t)
    have c0 : 0 < 1 + q := by linarith
    have e1 : ((CheapForecast.info l a t)⁻¹ *ᵥ a t) ⬝ᵥ a t = q := dotProduct_comm _ _
    have e2 : a t ⬝ᵥ (CheapForecast.info l a t)⁻¹ *ᵥ a t = q := rfl
    rw [CheapForecast.info_succ_form, mulVec_smul, CheapForecast.mul_inv_vec G0] at h
    simp only [smul_dotProduct, dotProduct_smul, smul_eq_mul, e1, e2] at h
    have e3 : 2 * ((1 + q)⁻¹ * q) - ((1 + q)⁻¹ * ((1 + q)⁻¹ * q) + ((1 + q)⁻¹ * q) ^ 2) = q / (1 + q) := by field_simp; ring
    rw [e3] at h
    refine le_trans ?_ h
    rw [div_le_div_iff₀ (by norm_num) c0]; linarith
  have nn : ∀ t, 0 ≤ CheapForecast.novel l a t := fun t => CheapForecast.ih_nonneg (CheapForecast.info_pos l0 _) _
  have h := CheapForecast.novel_sum l0 short T
  have h1 : (#{t ∈ range T | 1 / 2 ≤ CheapForecast.ih (CheapForecast.info l a t) (a t)} : ℝ) * (1 / 3) ≤ ∑ t ∈ range T, CheapForecast.novel l a t := by
    refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg (filter_subset (fun t => 1 / 2 ≤ CheapForecast.ih (CheapForecast.info l a t) (a t)) _) fun t _ _ => nn t)
    rw [← nsmul_eq_mul]
    exact card_nsmul_le_sum _ _ _ fun t ht => each t (mem_filter.1 ht).2
  linarith

/-! ## Joined, for numbers -/

/-- Most of the mean lies in the turns that aren't odd. -/
lemma mostly {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) (p1 : ∑ o, p o = 1) {X : Ω → ℝ} {X₀ : ℝ} (hX : ∀ o, X o ≤ X₀) (odd : Ω → Prop) [DecidablePred odd] (few : X₀ * ∑ o, p o * (if odd o then 1 else 0) ≤ (∑ o, p o * X o) / 2) (b0 : 0 ≤ ∑ o, p o * X o) :
    (∑ o, p o * X o) ^ 2 / 4 ≤ ∑ o, p o * (if odd o then 0 else X o ^ 2) := by
  set b := ∑ o, p o * X o
  have h1 : b / 2 ≤ ∑ o, p o * (if odd o then 0 else X o) := by
    have : b ≤ X₀ * ∑ o, p o * (if odd o then 1 else 0) + ∑ o, p o * (if odd o then 0 else X o) := by
      rw [mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun o _ => ?_
      split_ifs
      · nlinarith [mul_le_mul_of_nonneg_left (hX o) (p0 o)]
      · simp
    linarith
  have h2 : (∑ o, p o * (if odd o then 0 else X o)) ^ 2 ≤ ∑ o, p o * (if odd o then 0 else X o ^ 2) := by
    have h := sum_mul_sq_le_sq_mul_sq (univ : Finset Ω) (fun o => √(p o)) fun o => √(p o) * (if odd o then 0 else X o)
    have e1 : ∀ o, √(p o) * (√(p o) * (if odd o then 0 else X o)) = p o * (if odd o then 0 else X o) := fun o => by rw [← mul_assoc, Real.mul_self_sqrt (p0 o)]
    have e2 : ∀ o, (√(p o) * (if odd o then 0 else X o)) ^ 2 = p o * (if odd o then 0 else X o ^ 2) := fun o => by rw [mul_pow, Real.sq_sqrt (p0 o)]; split_ifs <;> simp
    simpa only [e1, e2, Real.sq_sqrt (p0 _), p1, one_mul] using h
  have h3 := pow_le_pow_left₀ (by linarith : 0 ≤ b / 2) h1 2
  calc b ^ 2 / 4 = (b / 2) ^ 2 := by ring
    _ ≤ _ := h3.trans h2

/-- **It falls like 1 over the time**, but for the odd turns. -/
theorem falls {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) (p1 : ∑ o, p o = 1) {X : ℕ → Ω → ℝ} {X₀ k B : ℝ} (x0 : ∀ t o, 0 ≤ X t o) (hX : ∀ t o, X t o ≤ X₀) (k0 : 0 < k) (odd : ℕ → Ω → Prop) [∀ t, DecidablePred (odd t)] {τ : ℕ} (hτ : 0 < τ)
    (down : ∀ t < τ, ∑ o, p o * X (t + 1) o ≤ ∑ o, p o * X t o - k * ∑ o, p o * (if odd t o then 0 else X t o ^ 2))
    (few : ∑ t ∈ range τ, ∑ o, p o * (if odd t o then 1 else 0) ≤ B) :
    ∑ o, p o * X τ o ≤ (4 / k + 2 * X₀ * B) / τ := by
  let b : ℕ → ℝ := fun t => ∑ o, p o * X t o
  let β : ℕ → ℝ := fun t => ∑ o, p o * (if odd t o then 1 else 0)
  have t0 : (0 : ℝ) < τ := by exact_mod_cast hτ
  have b0 : ∀ t, 0 ≤ b t := fun t => sum_nonneg fun o _ => mul_nonneg (p0 o) (x0 t o)
  have β0 : ∀ t, 0 ≤ β t := fun t => sum_nonneg fun o _ => mul_nonneg (p0 o) (by split_ifs <;> norm_num)
  have B0 : 0 ≤ B := (sum_nonneg fun t _ => β0 t).trans few
  have X00 : 0 ≤ X₀ := by
    obtain ⟨o⟩ : Nonempty Ω := by
      by_contra h; rw [not_nonempty_iff] at h; simp at p1
    exact (x0 0 o).trans (hX 0 o)
  have next : ∀ t < τ, b (t + 1) ≤ b t := fun t h => (down t h).trans (sub_le_self _ (mul_nonneg k0.le (sum_nonneg fun o _ => mul_nonneg (p0 o) (by split_ifs <;> positivity))))
  have fall : ∀ t ≤ τ, b τ ≤ b t := fun t h => by
    have a : Antitone fun t => b (min t τ) := antitone_nat_of_succ_le fun t => by
      rcases lt_or_ge t τ with q | q
      · rw [min_eq_left q, min_eq_left q.le]; exact next t q
      · rw [min_eq_right q, min_eq_right (by omega)]
    simpa [h] using a h
  change b τ ≤ _
  rcases (b0 τ).eq_or_lt with e | bp
  · rw [← e]; positivity
  have key : ∀ t ≤ τ, k / 4 * (t - 2 * X₀ / b τ * ∑ s ∈ range t, β s) ≤ (b t)⁻¹ := fun t => by
    induction t with
    | zero => intro _; simpa using b0 0
    | succ t ih =>
      intro ht
      have i := ih (by omega)
      have q0 : 0 < b t := bp.trans_le (fall t (by omega))
      have q1 : 0 < b (t + 1) := bp.trans_le (fall _ ht)
      rw [sum_range_succ]; push_cast
      by_cases f : X₀ * β t ≤ b t / 2
      · have m := mostly p0 p1 (hX t) (odd t) f (b0 t)
        have s : b (t + 1) ≤ b t - k * (b t ^ 2 / 4) := (down t (by omega)).trans (sub_le_sub_left (mul_le_mul_of_nonneg_left m k0.le) _)
        have up : (b t)⁻¹ + k / 4 ≤ (b (t + 1))⁻¹ := by
          rw [← one_div (b (t + 1)), le_div_iff₀ q1]
          calc ((b t)⁻¹ + k / 4) * b (t + 1) ≤ ((b t)⁻¹ + k / 4) * (b t - k * (b t ^ 2 / 4)) := mul_le_mul_of_nonneg_left s (by positivity)
            _ = 1 - (k * b t / 4) ^ 2 := by field_simp; ring
            _ ≤ 1 := by linarith [sq_nonneg (k * b t / 4)]
        have g : 0 ≤ k / 4 * (2 * X₀ / b τ * β t) := mul_nonneg (by positivity) (mul_nonneg (by positivity) (β0 t))
        linarith
      · have up : (b t)⁻¹ ≤ (b (t + 1))⁻¹ := inv_anti₀ q1 (next t (by omega))
        have g : 1 ≤ 2 * X₀ / b τ * β t := by
          rw [div_mul_eq_mul_div, le_div_iff₀ bp]
          have := fall t (by omega)
          linarith [not_le.1 f]
        have := mul_le_mul_of_nonneg_left g (by positivity : 0 ≤ k / 4)
        linarith
  have h := key τ le_rfl
  have c := mul_le_mul_of_nonneg_left few (by positivity : 0 ≤ 2 * X₀ / b τ)
  have h1 : k / 4 * (τ - 2 * X₀ / b τ * B) ≤ (b τ)⁻¹ := le_trans (mul_le_mul_of_nonneg_left (by linarith) (by positivity)) h
  have h2 := mul_le_mul_of_nonneg_right h1 bp.le
  rw [inv_mul_cancel₀ bp.ne'] at h2
  have h3 : k / 4 * (τ - 2 * X₀ / b τ * B) * b τ = k / 4 * (τ * b τ - 2 * X₀ * B) := by field_simp
  rw [h3] at h2
  rw [le_div_iff₀ t0]
  have h4 : τ * b τ - 2 * X₀ * B ≤ 4 / k := by
    rw [le_div_iff₀ k0]; linarith
  linarith

end LessToLearn
end Bamdp
#print axioms Bamdp.LessToLearn.step
#print axioms Bamdp.LessToLearn.all_ways
#print axioms Bamdp.LessToLearn.rarely
#print axioms Bamdp.LessToLearn.falls
