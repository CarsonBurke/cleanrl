import BamdpAnyLife

/-!
# Doubt falls fast, then slow, under any use

`BamdpAnyLife` counted turns that show much, and paid for each as if all doubt from birth were still there. That leaves a term of the order `D² X₀ log`, which hides all else unless a life is very long. Counting isn't needed: an act at most 1 long can show no more, beside the noise, than what is left to learn at that turn (`no_more`). So the odds at each turn go by `left` itself.

* `turn`: at EVERY turn the doubt `X`, summed over `D` ways, falls in the mean by `(u / D) X² / (1 + X)`: by a steady share while it is above the noise, and as `X²` below. `at_mean`: at least so at the mean.
* `even`: on the scale `1 / X - log X` each turn is one even step `u / D`.
* `still`: after `τ` turns the mean doubt is at most `2 D / (u τ) + (D / l) exp (- u τ / (2 D))`.
* `whole`, `life`: summed over a life, and with prices, `u` fit to `T`: at most `2 D √(a T (D / l + 1 + log T)) + D / l`.

**Reading.** For noise `v` and doubt `X₀` in all at birth set `D / l = X₀ / v` and multiply by `v`: `2 D v / (u τ) + X₀ exp (- u τ / (2 D))` (by hand). Doubt from birth is forgotten at an exponential rate, and what stays is in step with the noise. Use is any rule that goes by what came before. In a small simulation (`D` 1, 2, 4, noise 1 to .0001, six rules of use) it held in all 540 cells. Where the fast part was over (`D` 1 and 2, `u D = .1`, 1000 turns) it was 2 to 4 times the doubt with no use at all, the slowest to learn there; while the fast part lasts it can be up to 5e5 times too high.

For a whole life the gain over `BamdpAnyUse` is smaller: with price `a` and noise `v`, `life` reads `2 D √(a T (X₀ + v (1 + log T))) + X₀`, and at little noise is below it only once `1 + log T` is above about `2 D`; at noise 1 and doubt 1 each way, never.

## Limits

* An upper side. The rate `u / (2 D)` of the fast part doesn't gain from low noise, though a departure then shows much: it is safe against use that hides it, and may be far too slow otherwise.
* In `life` one steady `u` serves both parts, so `X₀` stays under the root, and at little noise it pays far more than looking first would. `BamdpPaidByDoubt` lets departures end. `u` is fit to `T` and to what is known at birth, and is given.
* Acts at most 1 long for every draw (`short`), so `u D` at most 1. `ByPast` and use by news: see `BamdpAnyLife`. Doubt as for normal noise and prior, linear, one joint of `D` ways all life long.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace FastThenSlow
open ShapeConvex Drawn LessToLearn AnyLife CheapForecast

variable {d S : Type*} [Fintype d] [DecidableEq d] [Fintype S] [DecidableEq S] {T : ℕ}

lemma way_pos {R : Matrix d d ℝ} (hR : R.PosDef) (i : d) : 0 < doubt R (Pi.single i 1) := by
  have h := hR.inv.diag_pos (i := i)
  simpa [doubt] using h

/-- **No act shows more than there is to learn**, for its length. -/
theorem no_more {R : Matrix d d ℝ} (hR : R.PosDef) (a : d → ℝ) : doubt R a ≤ (a ⬝ᵥ a) * total R := by
  set z := R⁻¹ *ᵥ a with hz
  set q := doubt R a with hq
  have q0 : 0 ≤ q := ih_nonneg hR a
  have eq : a ⬝ᵥ z = q := rfl
  have form : z ⬝ᵥ R *ᵥ z = q := by rw [hz, mul_inv_vec hR, dotProduct_comm]; exact eq
  have each : ∀ i, z i ^ 2 ≤ doubt R (Pi.single i 1) * q := fun i => by
    have M0 : 0 < doubt R (Pi.single i 1) := way_pos hR i
    set M := doubt R (Pi.single i 1)
    have h := below hR ((z i / M) • Pi.single i 1) z
    have e : doubt R ((z i / M) • Pi.single i 1) = (z i / M) ^ 2 * M := by
      simp only [M, doubt, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]; ring
    rw [e, form, smul_dotProduct, single_dotProduct, one_mul, smul_eq_mul] at h
    have h1 : 2 * (z i / M * z i) - (z i / M) ^ 2 * M = z i ^ 2 / M := by field_simp; ring
    have h2 : z i ^ 2 / M ≤ q := by linarith
    rw [div_le_iff₀ M0] at h2; linarith
  have all : z ⬝ᵥ z ≤ total R * q := by
    unfold total; rw [sum_mul, dotProduct]
    exact sum_le_sum fun i _ => by have := each i; rwa [pow_two] at this
  have cs := sum_mul_sq_le_sq_mul_sq (univ : Finset d) a z
  have cs' : q ^ 2 ≤ (a ⬝ᵥ a) * (z ⬝ᵥ z) := by simpa only [dotProduct, pow_two, ← eq] using cs
  have a0 : 0 ≤ a ⬝ᵥ a := sum_nonneg fun i _ => mul_self_nonneg _
  rcases q0.eq_or_lt with e | qp
  · rw [← e]; exact mul_nonneg a0 (total_nonneg hR)
  · have := cs'.trans (mul_le_mul_of_nonneg_left all a0)
    by_contra g
    nlinarith [mul_pos (sub_pos.2 (not_le.1 g)) qp]

variable {m : ℕ → (Fin T → S) → d → ℝ} {w : S → d → ℝ} {l u : ℝ}

/-- **One turn of a life**, at every turn. -/
theorem turn [Nonempty d] [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (nought : ∑ s, w s = 0) (u0 : 0 ≤ u) (shape : ∑ s, (Fintype.card S : ℝ)⁻¹ • one (w s) = u • (1 : Matrix d d ℝ))
    (short : ∀ ω t, act m w ω t ⬝ᵥ act m w ω t ≤ 1) {t : ℕ} (h : t < T) :
    mean (left l m w (t + 1)) ≤ mean (fun ω => left l m w t ω - u / Fintype.card d * (left l m w t ω ^ 2 / (1 + left l m w t ω))) := by
  have c : (Fintype.card S : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [← redraw ⟨t, h⟩ (left l m w (t + 1))]
  refine mean_mono fun ω => ?_
  have G := info_pos (φ := act m w ω) l0 t
  have e1 : ∀ s, left l m w (t + 1) (Function.update ω ⟨t, h⟩ s) = total (info l (act m w ω) t + one (m t ω + w s)) := fun s => by
    unfold left; rw [info_succ, same_past hm h, act_drawn hm h]; rfl
  simp only [e1]
  rw [mul_sum]
  have p1 : ∑ _s : S, (Fintype.card S : ℝ)⁻¹ = 1 := by simp [c]
  have X0 : 0 ≤ left l m w t ω := total_nonneg G
  refine (all_ways (δ := left l m w t ω) G p1 (fun _ => by positivity) (m t ω) (by rw [← smul_sum, nought, smul_zero]) u0 shape X0 fun y => ?_).trans (le_of_eq ?_)
  · rw [← shape, sum_mulVec, dotProduct_sum, mul_sum]
    refine sum_le_sum fun s _ => ?_
    rw [smul_mulVec, dotProduct_smul, one_form, smul_eq_mul]
    have q : doubt (info l (act m w ω) t) (m t ω + w s) ≤ left l m w t ω := by
      refine (no_more G _).trans ?_
      have := short (Function.update ω ⟨t, h⟩ s) t
      rw [act_drawn hm h] at this
      exact mul_le_of_le_one_left X0 this
    have := mul_le_mul_of_nonneg_left q (mul_nonneg (by positivity : 0 ≤ (Fintype.card S : ℝ)⁻¹) (sq_nonneg (w s ⬝ᵥ y)))
    linarith
  · change left l m w t ω - _ * left l m w t ω ^ 2 = _
    have : 0 < 1 + left l m w t ω := by linarith
    field_simp

/-- The fall is at least that at the mean. -/
lemma at_mean [Nonempty S] {X : (Fin T → S) → ℝ} (X0 : ∀ ω, 0 ≤ X ω) {k : ℝ} (k0 : 0 ≤ k) :
    mean (fun ω => X ω - k * (X ω ^ 2 / (1 + X ω))) ≤ mean X - k * (mean X ^ 2 / (1 + mean X)) := by
  have n : (Fintype.card (Fin T → S) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  set b := mean X with hb
  have b0 : 0 ≤ b := sum_nonneg fun ω _ => mul_nonneg (by positivity) (X0 ω)
  have b1 : 0 < 1 + b := by linarith
  set g := 1 - 1 / (1 + b) ^ 2
  have tan : ∀ ω, X ω - k * (X ω ^ 2 / (1 + X ω)) ≤ X ω - k * (b ^ 2 / (1 + b) + g * (X ω - b)) := fun ω => by
    have x1 : 0 < 1 + X ω := by linarith [X0 ω]
    refine sub_le_sub_left (mul_le_mul_of_nonneg_left ?_ k0) _
    have e : X ω ^ 2 / (1 + X ω) - (b ^ 2 / (1 + b) + g * (X ω - b)) = (X ω - b) ^ 2 / ((1 + X ω) * (1 + b) ^ 2) := by
      simp only [g]; field_simp; ring
    have : 0 ≤ (X ω - b) ^ 2 / ((1 + X ω) * (1 + b) ^ 2) := by positivity
    linarith
  refine (mean_mono tan).trans (le_of_eq ?_)
  have e : ∀ ω, (Fintype.card (Fin T → S) : ℝ)⁻¹ * (X ω - k * (b ^ 2 / (1 + b) + g * (X ω - b)))
      = (1 - k * g) * ((Fintype.card (Fin T → S) : ℝ)⁻¹ * X ω) + (Fintype.card (Fin T → S) : ℝ)⁻¹ * (k * g * b - k * (b ^ 2 / (1 + b))) := fun ω => by ring
  have hb' : ∑ ω, (Fintype.card (Fin T → S) : ℝ)⁻¹ * X ω = b := rfl
  unfold mean
  rw [sum_congr rfl fun ω _ => e ω, sum_add_distrib, ← mul_sum, hb', sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ n]
  ring

/-- One step of the fall, on the scale where it is even. -/
lemma even {b b' k : ℝ} (b0 : 0 < b) (b0' : 0 < b') (k0 : 0 ≤ k) (h : b' ≤ b - k * (b ^ 2 / (1 + b))) : 1 / b - Real.log b + k ≤ 1 / b' - Real.log b' := by
  have le : b' ≤ b := h.trans (sub_le_self _ (by positivity))
  have l1 := Real.log_le_sub_one_of_pos (div_pos b0' b0)
  rw [Real.log_div b0'.ne' b0.ne'] at l1
  have r : (b - b') / b ^ 2 ≤ 1 / b' - 1 / b := by
    rw [div_sub_div _ _ b0'.ne' b0.ne', div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (mul_nonneg (sub_nonneg.2 le) (sub_nonneg.2 le)) b0.le]
  have s : k ≤ (b - b') / b ^ 2 + (1 - b' / b) := by
    have : (b - b') / b ^ 2 + (1 - b' / b) = (b - b') * ((1 + b) / b ^ 2) := by field_simp
    rw [this]
    have h1 := mul_le_mul_of_nonneg_right (show k * (b ^ 2 / (1 + b)) ≤ b - b' by linarith) (show 0 ≤ (1 + b) / b ^ 2 by positivity)
    have : k * (b ^ 2 / (1 + b)) * ((1 + b) / b ^ 2) = k := by field_simp
    linarith
  linarith

/-- **Fast, then slow.** -/
theorem still [Nonempty d] [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (nought : ∑ s, w s = 0) (u0 : 0 < u) (shape : ∑ s, (Fintype.card S : ℝ)⁻¹ • one (w s) = u • (1 : Matrix d d ℝ))
    (short : ∀ ω t, act m w ω t ⬝ᵥ act m w ω t ≤ 1) {τ : ℕ} (h0 : 0 < τ) (hτ : τ ≤ T) :
    mean (left l m w τ) ≤ 2 * Fintype.card d / (u * τ) + Fintype.card d / l * Real.exp (-(u * τ / (2 * Fintype.card d))) := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have t0 : (0 : ℝ) < τ := by exact_mod_cast h0
  have n : (0 : ℝ) < Fintype.card (Fin T → S) := by exact_mod_cast Fintype.card_pos
  have b0 : ∀ t, 0 < mean (left l m w t) := fun t => by
    refine sum_pos (fun ω _ => mul_pos (inv_pos.2 n) ?_) univ_nonempty
    exact sum_pos (fun i _ => way_pos (info_pos l0 t) i) univ_nonempty
  have first : mean (left l m w 0) = Fintype.card d / l := by
    unfold mean; simp only [left_first l0]; rw [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ n.ne', one_mul]
  have key : ∀ t ≤ τ, 1 / mean (left l m w 0) - Real.log (mean (left l m w 0)) + t * (u / Fintype.card d) ≤ 1 / mean (left l m w t) - Real.log (mean (left l m w t)) := fun t => by
    induction t with
    | zero => intro _; simp
    | succ t ih =>
      intro ht
      have i := ih (by omega)
      have := even (b0 t) (b0 (t + 1)) (by positivity) ((turn l0 hm nought u0.le shape short (by omega)).trans (at_mean (fun ω => total_nonneg (info_pos l0 t)) (by positivity)))
      push_cast; linarith
  have h := key τ le_rfl
  rw [first] at h
  set b := mean (left l m w τ)
  have bp : 0 < b := b0 τ
  set y := u * τ / (2 * Fintype.card d) with hy
  have y0 : 0 < y := by positivity
  have e : τ * (u / Fintype.card d) = 2 * y := by rw [hy]; field_simp
  have x0 : (0 : ℝ) < Fintype.card d / l := by positivity
  have x1 : 0 < 1 / ((Fintype.card d : ℝ) / l) := by positivity
  rw [e] at h
  have e2 : 2 * Fintype.card d / (u * τ) = 1 / y := by rw [hy]; field_simp
  rw [e2]
  by_cases g : y ≤ 1 / b
  · have : b ≤ 1 / y := by rw [le_div_iff₀ y0]; rw [le_div_iff₀ bp] at g; linarith
    have : 0 < Fintype.card d / l * Real.exp (-y) := by positivity
    linarith
  · have h2 : Real.log b ≤ Real.log (Fintype.card d / l) + -y := by linarith [not_le.1 g]
    have h3 := Real.exp_le_exp.2 h2
    rw [Real.exp_add, Real.exp_log bp, Real.exp_log x0] at h3
    have : 0 < 1 / y := by positivity
    linarith

/-- **All the doubt of a life.** -/
theorem whole [Nonempty d] [Nonempty S] (l0 : 0 < l) (hm : ByPast m) (nought : ∑ s, w s = 0) (u0 : 0 < u) (shape : ∑ s, (Fintype.card S : ℝ)⁻¹ • one (w s) = u • (1 : Matrix d d ℝ))
    (short : ∀ ω t, act m w ω t ⬝ᵥ act m w ω t ≤ 1) :
    ∑ t ∈ range T, mean (left l m w t) ≤ Fintype.card d / l + 2 * Fintype.card d / u * (Fintype.card d / l + (1 + Real.log T)) := by
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have n : (Fintype.card (Fin T → S) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  set y := u / (2 * Fintype.card d) with hy
  have y0 : 0 < y := by positivity
  have e2 : 2 * Fintype.card d / u = 1 / y := by rw [hy]; field_simp
  have first : mean (left l m w 0) = Fintype.card d / l := by
    unfold mean; simp only [left_first l0]; rw [sum_const, card_univ, nsmul_eq_mul, ← mul_assoc, mul_inv_cancel₀ n, one_mul]
  set r := Real.exp (-y) with hr
  have r0 : 0 < r := Real.exp_pos _
  have r1 : r * (1 + y) ≤ 1 := by
    have := Real.add_one_le_exp y
    calc r * (1 + y) ≤ r * Real.exp y := mul_le_mul_of_nonneg_left (by linarith) r0.le
      _ = 1 := by rw [hr, ← Real.exp_add]; simp
  have each : ∀ t ∈ range T, mean (left l m w (t + 1)) ≤ 1 / y * (1 / (t + 1)) + Fintype.card d / l * r ^ (t + 1) := fun t ht => by
    refine (still l0 hm nought u0 shape short (Nat.succ_pos t) (mem_range.1 ht)).trans (le_of_eq ?_)
    congr 1
    · rw [← e2]; push_cast; field_simp
    · rw [hr, ← Real.exp_natCast_mul]; congr 2; rw [hy]; push_cast; field_simp
  have geo : ∀ N : ℕ, ∑ t ∈ range N, r ^ (t + 1) ≤ 1 / y * (1 - r ^ N) := fun N => by
    induction N with
    | zero => simp
    | succ N ih =>
      rw [sum_range_succ]
      have : r ^ (N + 1) ≤ 1 / y * (r ^ N - r ^ (N + 1)) := by
        rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ y0, pow_succ]
        nlinarith [mul_le_mul_of_nonneg_left r1 (pow_nonneg r0.le N)]
      linarith
  have geo' : ∑ t ∈ range T, r ^ (t + 1) ≤ 1 / y := (geo T).trans (mul_le_of_le_one_right (by positivity) (by linarith [pow_nonneg r0.le T]))
  have pos : 0 ≤ mean (left l m w T) := sum_nonneg fun ω _ => mul_nonneg (by positivity) (total_nonneg (info_pos l0 T))
  have h := sum_range_succ (fun t => mean (left l m w t)) T
  rw [sum_range_succ', first] at h
  have h2 := sum_le_sum each
  rw [sum_add_distrib, ← mul_sum, ← mul_sum] at h2
  have h3 := mul_le_mul_of_nonneg_left (logs T) (by positivity : 0 ≤ 1 / y)
  have h4 := mul_le_mul_of_nonneg_left geo' (by positivity : 0 ≤ (Fintype.card d : ℝ) / l)
  rw [e2]
  linarith

/-- **A whole life, prices and doubt together**, `u` fit to its length. -/
theorem life [Nonempty d] (l0 : 0 < l) {a : ℝ} (a0 : 0 < a) (T0 : 0 < T) {m : ℕ → (Fin T → d × Bool) → d → ℝ} (hm : ByPast m) {u : ℝ} (hu : u = √(4 * (Fintype.card d / l + (1 + Real.log T)) / (a * T)))
    (short : ∀ ω t, act m (side d u) ω t ⬝ᵥ act m (side d u) ω t ≤ 1) :
    ∑ t ∈ range T, (a / 2 * (u * Fintype.card d) + mean (left l m (side d u) t)) ≤ 2 * Fintype.card d * √(a * T * (Fintype.card d / l + (1 + Real.log T))) + Fintype.card d / l := by
  have t0 : (0 : ℝ) < T := by exact_mod_cast T0
  have D0 : (0 : ℝ) < Fintype.card d := by exact_mod_cast Fintype.card_pos
  have L0 : 0 < (Fintype.card d : ℝ) / l + (1 + Real.log T) := by
    have := Real.log_natCast_nonneg T
    have : 0 < (Fintype.card d : ℝ) / l := by positivity
    linarith
  have h := fun (u0 : 0 < u) => whole l0 hm (side_nought u) u0 (side_shape u0.le) short
  set L := (Fintype.card d : ℝ) / l + (1 + Real.log T)
  have u0 : 0 < u := by rw [hu]; positivity
  have h := h u0
  have uu : u ^ 2 * (a * T) = 4 * L := by rw [hu, Real.sq_sqrt (by positivity)]; field_simp
  have r : √(a * T * L) = a * T * u / 2 := by
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]; nlinarith [uu]
  have r2 : 2 * Fintype.card d / u * L = Fintype.card d * (a * T * u / 2) := by
    field_simp; nlinarith [uu]
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul, r]
  rw [r2] at h
  linarith

end FastThenSlow
end Bamdp
#print axioms Bamdp.FastThenSlow.no_more
#print axioms Bamdp.FastThenSlow.still
#print axioms Bamdp.FastThenSlow.whole
#print axioms Bamdp.FastThenSlow.life
