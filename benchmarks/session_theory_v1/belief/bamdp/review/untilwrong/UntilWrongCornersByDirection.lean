import BamdpCornersByDirection
import UntilWrongBentBelief

/-!
# A reading of `BamdpCornersByDirection`

* `any_life`: the floor of `any_agent` stands beside more rivals. They may ask any number of times before any episode, by the answers so far, live by any way, buy tellings in bundles at any price that is no less than `a i` a telling for each one number, and be told up to `l` an episode by living. What living tells in all `N` episodes is taken off `t`. `as_life`: each agent of the file is no better than one of these.
* `rest_life`: so at rest, if an episode tells of no number more than what would cost a small share of an episode's certainty loss. `bundles`: what to put for `a i`.
* `left_root`, `rest_square`, `sighted_square`: `39200 d ^ 2` in place of `24 d (d + 1) ^ 2`. The constant isn't tuned; it is the lesser of the two from about 1630 numbers.
* `floor_out`: with all prices above 0 the telling asked for in `any_agent` is always there, and the floor written out. `floor_ahead`: the same after any telling given for nothing, in the mean, for the whole life.
* `told_below`: the step in which the file has one more factor `d` for a correlated belief. It isn't needed.

Not here: the floor itself for a correlated belief; growth in `d` from below.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace ByDirection
namespace Checks
open BentBelief (law Plan mv)
open BentBelief.Checks (std scaled sq_cont sq_nn)

universe u
variable {ι : Type u} [Fintype ι] [DecidableEq ι] {f : (ι → ℝ) → ℝ}

/-! ### What is left, at the root of the number of directions -/

/-- A normal draw, and the same nearer by a factor `(1 + x) ^ (-1/2)`, `x = 1 / √d`: what is seen of the first at most one time in four is seen of the second at most .71 times. -/
lemma nearer [Nonempty ι] {x : ℝ} (x0 : 0 < x) (hd : Fintype.card ι * x ^ 2 = 1) {b : (ι → ℝ) → ℝ} (bm : Measurable b) (b01 : ∀ z, b z = 0 ∨ b z = 1) (ib : Integrable b (std ι)) (first : ∫ z, b z ∂std ι ≤ 1 / 4) :
    ∫ z, b ((√(1 + x))⁻¹ • z) ∂std ι ≤ 0.71 := by
  set u := √(1 + x) with hu
  have u0 : 0 < u := Real.sqrt_pos.2 (by linarith)
  have u2 : u ^ 2 = 1 + x := Real.sq_sqrt (by linarith)
  set v := √(1 + 2 * x) with hv
  have v0 : 0 < v := Real.sqrt_pos.2 (by linarith)
  have v2 : v ^ 2 = 1 + 2 * x := Real.sq_sqrt (by linarith)
  have two := scaled (κ := ι) (fun _ => (1 : ℝ)) v0
  simp only [integral_const, probReal_univ, one_smul, one_mul, v2] at two
  set R : (ι → ℝ) → ℝ := fun z => u ^ Fintype.card ι * Real.exp (-(x * (BentBelief.Checks.sq z / 2))) with hR
  have Rc : Continuous R := by have := sq_cont (κ := ι); rw [hR]; fun_prop
  have R0 : ∀ z, 0 ≤ R z := fun z => by positivity
  have Rb : ∀ z, R z ≤ u ^ Fintype.card ι := fun z => mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 (by have := sq_nn z; have := mul_nonneg x0.le (div_nonneg this zero_le_two); linarith))
  have iR2 : Integrable (fun z => R z ^ 2) (std ι) := (integrable_const ((u ^ Fintype.card ι) ^ 2)).mono' (Rc.pow 2).aestronglyMeasurable (.of_forall fun z => by
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact pow_le_pow_left₀ (R0 z) (Rb z) 2)
  have chi : ∫ z, R z ^ 2 ∂std ι ≤ 2 := by
    have e : ∀ z : ι → ℝ, R z ^ 2 = (u ^ 2) ^ Fintype.card ι * Real.exp (-((1 + 2 * x - 1) * (BentBelief.Checks.sq z / 2))) := fun z => by
      rw [hR]; simp only [mul_pow]; rw [← Real.exp_natCast_mul, pow_right_comm]; congr 2; push_cast; ring
    simp only [e]
    rw [integral_const_mul, u2]
    set J := ∫ z : ι → ℝ, Real.exp (-((1 + 2 * x - 1) * (BentBelief.Checks.sq z / 2))) ∂std ι
    have J0 : 0 ≤ J := integral_nonneg fun z => (Real.exp_pos _).le
    have k1 : 1 + x ≤ (1 + x ^ 2 / 2) * v := by
      refine le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow, v2]; nlinarith [pow_pos x0 2, pow_pos x0 3, pow_pos x0 4, pow_pos x0 5]
    have k2 : 1 + x ≤ Real.exp (x ^ 2 / 2) * v := k1.trans (mul_le_mul_of_nonneg_right (by linarith [Real.add_one_le_exp (x ^ 2 / 2)]) v0.le)
    have k3 : Real.exp (x ^ 2 / 2) ^ Fintype.card ι = Real.exp (1 / 2) := by
      rw [← Real.exp_natCast_mul]; congr 1; linear_combination hd / 2
    calc (1 + x) ^ Fintype.card ι * J ≤ (Real.exp (x ^ 2 / 2) * v) ^ Fintype.card ι * J := by gcongr
      _ = Real.exp (1 / 2) * (v ^ Fintype.card ι * J) := by rw [mul_pow, k3]; ring
      _ = Real.exp (1 / 2) := by rw [← two, mul_one]
      _ ≤ 2 := by
        have : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_natCast_mul]; norm_num
        nlinarith [BentBelief.Checks.e_up, Real.exp_pos (1 / 2 : ℝ)]
  have e : ∫ z, b (u⁻¹ • z) ∂std ι = ∫ z, b z * R z ∂std ι := by
    rw [scaled b u0, ← integral_const_mul, u2]
    exact integral_congr_ae (.of_forall fun z => by simp only [hR, add_sub_cancel_left]; ring)
  rw [e]
  have ibR : Integrable (fun z => b z * R z) (std ι) := (integrable_const (u ^ Fintype.card ι)).mono' (bm.mul Rc.measurable).aestronglyMeasurable (.of_forall fun z => by
    rw [Real.norm_eq_abs]; rcases b01 z with k | k <;> rw [k]
    · simp; positivity
    · rw [one_mul, abs_of_nonneg (R0 z)]; exact Rb z)
  have i1 : Integrable (fun z => 0.175 * R z ^ 2) (std ι) := iR2.const_mul _
  have i2 : Integrable (fun z => 10 / 7 * b z) (std ι) := ib.const_mul _
  have : ∫ z, b z * R z ∂std ι ≤ ∫ z, (0.175 * R z ^ 2 + 10 / 7 * b z) ∂std ι := integral_mono ibR (i1.add i2) fun z => by
    rcases b01 z with k | k <;> simp only [k]
    · nlinarith [sq_nonneg (R z)]
    · nlinarith [sq_nonneg (0.35 * R z - 1)]
  rw [integral_add i1 i2, integral_const_mul, integral_const_mul] at this
  linarith

/-- A number that is 0 at the mean and grows at least in proportion along every ray can't stay near its own mean: a normal draw and the same draw nearer by one part in `2 √d` are hard to tell apart. -/
lemma dent [Nonempty ι] {Φ : (ι → ℝ) → ℝ} (c : Continuous Φ) (star : ∀ r : ℝ, 0 < r → r ≤ 1 → ∀ z, Φ (r • z) ≤ r * Φ z) (i : Integrable Φ (std ι)) {h γ : ℝ} (γ0 : 0 < γ)
    (le : ∫ z, Φ z ∂std ι ≤ γ) (hg : γ - h ≤ γ / (70 * √(Fintype.card ι))) : γ / (140 * √(Fintype.card ι)) ≤ ∫ z, max (h - Φ z) 0 ∂std ι := by
  by_contra hn
  rw [not_le] at hn
  have d1 : (1 : ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos
  set s := √(Fintype.card ι : ℝ) with hs
  have s1 : 1 ≤ s := Real.one_le_sqrt.2 d1
  have ss : s ^ 2 = Fintype.card ι := Real.sq_sqrt (by linarith)
  set x := 1 / s with hx
  have x0 : 0 < x := by positivity
  have x1 : x ≤ 1 := by rw [hx, div_le_one (by linarith)]; exact s1
  have hg : γ - h ≤ x * γ / 70 := hg.trans (le_of_eq (by rw [hx]; field_simp))
  have hn : ∫ z, max (h - Φ z) 0 ∂std ι < x * γ / 140 := hn.trans_le (le_of_eq (by rw [hx]; field_simp))
  have xγ : x * γ ≤ γ := mul_le_of_le_one_left γ0.le x1
  have h0 : 69 / 70 * γ ≤ h := by linarith
  have hp : 0 < h := by linarith
  have iY : Integrable (fun z => max (h - Φ z) 0) (std ι) := ((integrable_const h).sub i).pos_part
  have ia : Integrable (fun z => |Φ z - h|) (std ι) := (i.sub (integrable_const h)).abs
  have mean : ∫ z, |Φ z - h| ∂std ι ≤ x * γ / 35 := by
    have e : ∀ z, |Φ z - h| = (Φ z - h) + 2 * max (h - Φ z) 0 := fun z => by
      rcases le_total (Φ z) h with k | k
      · rw [abs_of_nonpos (by linarith), max_eq_left (by linarith)]; ring
      · rw [abs_of_nonneg (by linarith), max_eq_right (by linarith)]; ring
    have i1 : Integrable (fun z => Φ z - h) (std ι) := i.sub (integrable_const h)
    simp only [e]
    rw [integral_add i1 (iY.const_mul 2), integral_sub i (integrable_const h), integral_const_mul]
    simp only [integral_const, probReal_univ, one_smul]; linarith
  set B : Set (ι → ℝ) := {z | x / 8 * h ≤ |Φ z - h|} with hB
  have mB : MeasurableSet B := measurableSet_le measurable_const (c.sub continuous_const).abs.measurable
  set b : (ι → ℝ) → ℝ := B.indicator fun _ => 1 with hb
  have b01 : ∀ z, b z = 0 ∨ b z = 1 := fun z => by by_cases k : z ∈ B <;> simp [hb, k]
  have bm : Measurable b := measurable_const.indicator mB
  have ib : Integrable b (std ι) := (integrable_const 1).indicator mB
  have first : ∫ z, b z ∂std ι ≤ 1 / 4 := by
    have m := mul_meas_ge_le_integral_of_nonneg (μ := std ι) (.of_forall fun z => abs_nonneg (Φ z - h)) ia (x / 8 * h)
    have e : ∫ z, b z ∂std ι = (std ι).real B := by rw [hb, integral_indicator mB]; simp
    rw [e]
    have m2 : x / 8 * h * (std ι).real B ≤ x * γ / 35 := m.trans mean
    by_contra k
    have := mul_lt_mul_of_pos_left (not_le.1 k) (show 0 < x / 8 * h by positivity)
    nlinarith
  set u := √(1 + x) with hu
  have u0 : 0 < u := Real.sqrt_pos.2 (by linarith)
  have second := nearer x0 (by rw [← ss, hx]; field_simp) bm b01 ib first
  rw [← hu] at second
  -- one draw good at both
  have ib2 : Integrable (fun z => b (u⁻¹ • z)) (std ι) := (integrable_const (1 : ℝ)).mono' (bm.comp (by fun_prop)).aestronglyMeasurable (.of_forall fun z => by
    rw [Real.norm_eq_abs]; rcases b01 (u⁻¹ • z) with k | k <;> rw [k] <;> simp)
  obtain ⟨z, hz⟩ : ∃ z, b z + b (u⁻¹ • z) < 1 := by
    by_contra k
    have : ∫ _ : ι → ℝ, (1 : ℝ) ∂std ι ≤ ∫ z, (b z + b (u⁻¹ • z)) ∂std ι := integral_mono (integrable_const _) (ib.add ib2) fun z => not_lt.1 fun l => k ⟨z, l⟩
    rw [integral_add ib ib2] at this
    simp only [integral_const, probReal_univ, one_smul] at this; linarith
  have out : ∀ y, b y < 1 → |Φ y - h| < x / 8 * h := fun y k => by
    by_contra l
    have : b y = 1 := Set.indicator_of_mem (show y ∈ B from not_lt.1 l) _
    linarith
  have g1 := abs_lt.1 (out z (by rcases b01 (u⁻¹ • z) with k | k <;> linarith))
  have g2 := abs_lt.1 (out (u⁻¹ • z) (by rcases b01 z with k | k <;> linarith))
  have r1 : u⁻¹ ≤ 1 - x / 4 := by
    rw [inv_le_comm₀ u0 (by linarith)]
    refine Real.le_sqrt_of_sq_le ?_
    rw [inv_pow, inv_le_comm₀ (by have : 0 < 1 - x / 4 := by linarith
                                  positivity) (by linarith), ← one_div, div_le_iff₀ (by linarith)]
    nlinarith [pow_pos x0 2, pow_pos x0 3]
  have st := star u⁻¹ (inv_pos.2 u0) (by linarith) z
  have : u⁻¹ * Φ z ≤ (1 - x / 4) * ((1 + x / 8) * h) := mul_le_mul r1 (by linarith) (by nlinarith) (by linarith)
  nlinarith [mul_pos (mul_pos x0 x0) hp]

/-- **Something is left**: after any telling that moves the hope, the mean held, by at most a share `δ` of the certainty loss, a share `η` of it is left and spread. -/
def Left (f : (ι → ℝ) → ℝ) (δ η : ℝ) : Prop := ∀ (m : ι → ℝ) (U V : ι → ℝ≥0), (∀ i, U i ≠ 0) → hope f m (U + V) - hope f m V ≤ δ * cert f m (U + V) →
  ∃ Y : (ι → ℝ) → ℝ, Measurable Y ∧ (∀ y, 0 ≤ Y y ∧ Y y ≤ cert f y V ∧ Y y ≤ cert f m (U + V)) ∧ η * cert f m (U + V) ≤ ∫ y, Y y ∂law m U

/-- What the file has. -/
lemma left_file [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) : Left f (1 / (2 * (Fintype.card ι + 1))) (1 / (6 * (Fintype.card ι + 1))) := fun m U V hU h => by
  obtain ⟨Y, a, b, c⟩ := left_over hc hi m hU (h.trans (le_of_eq (one_div_mul_eq_div _ _)))
  exact ⟨Y, a, b, (le_of_eq (one_div_mul_eq_div _ _)).trans c⟩

lemma law_std (m : ι → ℝ) (U : ι → ℝ≥0) : law m U = (std ι).map fun z => m + (fun i => √(U i : ℝ)) * z := by
  have h := law_scale (0 : ι → ℝ) (fun i => √(U i : ℝ)) 1
  have e : (fun i => sq (√(U i : ℝ)) * (1 : ι → ℝ≥0) i) = U := funext fun i => by
    ext; rw [NNReal.coe_mul, sq_coe]; erw [Real.sq_sqrt (U i).2]; simp
  rw [e] at h
  rw [law_shift, ← h, Measure.map_map (by fun_prop) (by fun_prop)]
  change (std ι).map _ = _
  congr 1; funext z; simp [Function.comp]

/-- **The same at the root**: `1 / (70 √d)` and `1 / (140 √d)`. -/
theorem left_root [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) : Left f (1 / (70 * √(Fintype.card ι))) (1 / (140 * √(Fintype.card ι))) := fun m U V hU small => by
  set γ := cert f m (U + V) with hγ
  set h := cert f m V with hh
  have h0 : 0 ≤ h := cert_nonneg hc hi m V
  obtain ⟨g, hg⟩ := line_under (hope_convex hc hi V) m
  set φ : (ι → ℝ) → ℝ := fun y => max (f y - f m - g (y - m)) 0 with hφ
  have fc := cont hc
  have φm : Continuous φ := by rw [hφ]; exact ((fc.sub continuous_const).sub (g.continuous.comp (continuous_id.sub continuous_const))).max continuous_const
  have φ0 : ∀ y, 0 ≤ φ y := fun y => le_max_right _ _
  have Yh : ∀ y, max (h - φ y) 0 ≤ h := fun y => max_le (by linarith [φ0 y]) h0
  have move : ∫ y, (hope f y V - hope f m V - g (y - m)) ∂law m U = γ - h ∧ Integrable (fun y => hope f y V - hope f m V - g (y - m)) (law m U) := by
    obtain ⟨i1, e1⟩ := hope_twice hc hi m U V
    obtain ⟨i2, e2⟩ := int_line g m U
    refine ⟨?_, (i1.sub (integrable_const _)).sub i2⟩
    rw [integral_sub (f := fun y => hope f y V - hope f m V) (g := fun y => g (y - m)) (i1.sub (integrable_const _)) i2, integral_sub i1 (integrable_const _), e1, e2]
    simp only [integral_const, probReal_univ, one_smul]; rw [hγ, hh, cert, cert]; ring
  have hle : h ≤ γ := by
    have := integral_nonneg (μ := law m U) (f := fun y => hope f y V - hope f m V - g (y - m)) fun y => by have := hg y; simp only [Pi.zero_apply]; linarith
    rw [move.1] at this; linarith
  have φle : ∀ y, φ y ≤ hope f y V - hope f m V - g (y - m) + h := fun y => by
    have a := cert_nonneg hc hi y V; have b := hg y
    rw [cert] at a
    refine max_le ?_ (by linarith)
    rw [hh, cert]; linarith
  have iφ : Integrable φ (law m U) := (move.2.add (integrable_const h)).mono' φm.aestronglyMeasurable (.of_forall fun y => by
    rw [Real.norm_eq_abs, abs_of_nonneg (φ0 y)]; exact φle y)
  have φγ : ∫ y, φ y ∂law m U ≤ γ := by
    refine (integral_mono iφ (move.2.add (integrable_const h)) φle).trans (le_of_eq ?_)
    have : ∫ y, (hope f y V - hope f m V - g (y - m) + h) ∂law m U = γ := by
      rw [integral_add move.2 (integrable_const _), move.1]; simp
    exact this
  refine ⟨fun y => max (h - φ y) 0, ((continuous_const.sub φm).max continuous_const).measurable, fun y => ⟨le_max_right _ _, max_le ?_ (cert_nonneg hc hi y V), (Yh y).trans hle⟩, ?_⟩
  · have b := hg y
    have := le_max_left (f y - f m - g (y - m)) 0
    simp only [hφ]; rw [hh, cert, cert]; linarith
  rcases (h0.trans hle).eq_or_lt with z | γ0
  · rw [← z, mul_zero]; exact integral_nonneg fun y => le_max_right _ _
  set T : (ι → ℝ) → ι → ℝ := fun z => m + (fun i => √(U i : ℝ)) * z with hT
  have Tc : Continuous T := by rw [hT]; fun_prop
  have k := dent (Φ := fun z => φ (T z)) (h := h) (γ := γ) (φm.comp Tc) (fun r r0 r1 z => ?_) (by
      rw [law_std, integrable_map_measure φm.aestronglyMeasurable Tc.aemeasurable] at iφ; exact iφ) γ0 (by
      rw [law_std, integral_map Tc.aemeasurable φm.aestronglyMeasurable] at φγ; exact φγ) (by
      have e : γ - h = hope f m (U + V) - hope f m V := by rw [hγ, hh, cert, cert]; ring
      rw [e]; exact small.trans (le_of_eq (one_div_mul_eq_div _ _)))
  · have cY : Continuous fun y => max (h - φ y) 0 := (continuous_const.sub φm).max continuous_const
    rw [law_std, integral_map Tc.aemeasurable cY.aestronglyMeasurable]
    exact (le_of_eq (one_div_mul_eq_div _ _)).trans k
  · have c := hc.2 (Set.mem_univ (T z)) (Set.mem_univ m) r0.le (show (0 : ℝ) ≤ 1 - r by linarith) (by ring)
    have e : T (r • z) = r • T z + (1 - r) • m := by funext i; simp only [hT, Pi.add_apply, Pi.mul_apply, Pi.smul_apply, smul_eq_mul]; ring
    have e2 : T (r • z) - m = r • (T z - m) := by rw [e]; module
    simp only [hφ]
    refine max_le ?_ (mul_nonneg r0.le (le_max_right _ _))
    rw [e2, map_smul, smul_eq_mul, e]
    simp only [smul_eq_mul] at c
    refine le_trans ?_ (mul_le_mul_of_nonneg_left (le_max_left _ _) r0.le)
    nlinarith

/-! ### More rivals: any order, bundles, and living that tells -/

/-- **A life of `n` episodes.** Any number of asks, one upon another, before any episode, each by the answers so far. An ask tells `t`, of as many numbers at once as one likes, at any cost `c` that is no less than `a i` for each telling of any *one* number `i`. An episode may be lived by any way: it loses the certainty loss and `x ≥ 0` more, and tells `u`, up to `l`, for nothing. -/
inductive Life (a : ι → ℝ) (l : ι → ℝ≥0) : ℕ → Type u
  | done : Life a l 0
  | ask {n : ℕ} (t : ι → ℝ≥0) (c : ℝ) (h : ∀ i, a i * t i ≤ c) (F : (ι → ℝ) → Life a l n) : Life a l n
  | live {n : ℕ} (x : ℝ) (hx : 0 ≤ x) (u : ι → ℝ≥0) (h : ∀ i, u i ≤ l i) (F : (ι → ℝ) → Life a l n) : Life a l (n + 1)

noncomputable def loss (f : (ι → ℝ) → ℝ) {a : ι → ℝ} {l : ι → ℝ≥0} : ∀ {n}, Life a l n → (ι → ℝ) → (ι → ℝ≥0) → ℝ≥0∞
  | _, .done, _, _ => 0
  | _, .ask t c _ F, m, p => ENNReal.ofReal c + ∫⁻ y, loss f (F y) y (p + t) ∂law m (mv p t)
  | _, .live x _ u _ F, m, p => ENNReal.ofReal (cert f m p⁻¹ + x) + ∫⁻ y, loss f (F y) y (p + u) ∂law m (mv p u)

lemma walk_on (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) [Nonempty ι] {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {l : ι → ℝ≥0} {p Q : ι → ℝ≥0} (hp : ∀ i, 0 < p i) {N : ℕ} {Z : (ι → ℝ) → ℝ} (Zm : Measurable Z)
    (Z0 : ∀ y, 0 ≤ Z y) (Zc : ∀ y, Z y ≤ cert f y Q⁻¹) (Za : ∀ y i, N * Z y ≤ a i * (Q i - p i - N * l i)) {n : ℕ} (L : Life a l n) :
    n ≤ N → ∀ (m : ι → ℝ) (q : ι → ℝ≥0) (w : ℝ), 0 ≤ w → p ≤ q → q ≤ Q → (∀ i, a i * (q i - p i) ≤ w + a i * ((N - n) * l i)) →
      ∫⁻ y, ENNReal.ofReal (n * Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ loss f L m q + ENNReal.ofReal w := by
  have inv : ∀ {x y : ι → ℝ≥0}, p ≤ x → x ≤ y → y⁻¹ ≤ x⁻¹ := fun hx h i => inv_anti₀ ((hp i).trans_le (hx i)) (h i)
  -- a telling, whoever pays
  have go : ∀ {n : ℕ} (F : (ι → ℝ) → Life a l n) (_ : ∀ y, n ≤ N → ∀ (m : ι → ℝ) (q : ι → ℝ≥0) (w : ℝ), 0 ≤ w → p ≤ q → q ≤ Q → (∀ i, a i * (q i - p i) ≤ w + a i * ((N - n) * l i)) →
      ∫⁻ y, ENNReal.ofReal (n * Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ loss f (F y) m q + ENNReal.ofReal w) (_ : n ≤ N) (m : ι → ℝ) (q t : ι → ℝ≥0) (w : ℝ), 0 ≤ w → p ≤ q → (∀ i, a i * ((q + t) i - p i) ≤ w + a i * ((N - n) * l i)) →
      ∫⁻ y, ENNReal.ofReal (n * Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ ∫⁻ y, loss f (F y) y (q + t) ∂law m (mv q t) + ENNReal.ofReal w := by
    intro n F ih hn m q t w w0 hpq paid
    have qt : q ≤ q + t := fun i => le_add_of_nonneg_right zero_le
    by_cases h : q + t ≤ Q
    · have := lintegral_mono (μ := law m (mv q t)) fun y => ih y hn y (q + t) w w0 (hpq.trans qt) h paid
      rw [lintegral_add_right _ measurable_const] at this
      simp only [lintegral_const, measure_univ, mul_one] at this
      refine le_trans (le_of_eq ?_) this
      rw [flow (by fun_prop), show mv q t + ((q + t)⁻¹ - Q⁻¹) = q⁻¹ - Q⁻¹ from funext fun i => tsub_add_tsub_cancel (inv hpq qt i) (inv (hpq.trans qt) h i)]
    · refine le_trans ?_ (le_add_of_nonneg_left zero_le)
      obtain ⟨k, hk⟩ : ∃ k, Q k < (q + t) k := by simpa [Pi.le_def] using h
      have h1 : (n : ℝ) ≤ N := by exact_mod_cast hn
      have : ∀ y, ENNReal.ofReal (n * Z y) ≤ ENNReal.ofReal w := fun y => ENNReal.ofReal_le_ofReal <| by
        have h2 : (Q k : ℝ) ≤ (q + t) k := by exact_mod_cast hk.le
        have h3 := mul_le_mul_of_nonneg_left h2 (ha k)
        have h4 := mul_le_mul_of_nonneg_right h1 (Z0 y)
        have h5 : 0 ≤ a k * (n * (l k : ℝ)) := mul_nonneg (ha k) (mul_nonneg (Nat.cast_nonneg _) (l k).2)
        have := Za y k; have := paid k; nlinarith
      exact (lintegral_mono this).trans (by simp)
  induction L with
  | done => intro _ m q w _ _ _ _; simp
  | ask t c h F ih =>
    intro hn m q w w0 hpq hqQ paid
    have c0 : 0 ≤ c := (mul_nonneg (ha (Classical.arbitrary ι)) (t _).2).trans (h (Classical.arbitrary ι))
    have := go F ih hn m q t (w + c) (by linarith) hpq fun i => by
      rw [Pi.add_apply, NNReal.coe_add]; linarith [paid i, h i]
    refine this.trans (le_of_eq ?_)
    rw [loss, ENNReal.ofReal_add w0 c0]; ring
  | @live n x hx v h F ih =>
    intro hn m q w w0 hpq hqQ paid
    have second := go F ih (by omega) m q v w w0 hpq fun i => by
      have h1 : (v i : ℝ) ≤ l i := by exact_mod_cast h i
      have := mul_le_mul_of_nonneg_left h1 (ha i)
      have := paid i; push_cast at this; rw [Pi.add_apply, NNReal.coe_add]; linarith
    have first : ∫⁻ y, ENNReal.ofReal (Z y) ∂law m (q⁻¹ - Q⁻¹) ≤ ENNReal.ofReal (cert f m q⁻¹ + x) := by
      have back : q⁻¹ - Q⁻¹ + Q⁻¹ = q⁻¹ := funext fun i => tsub_add_cancel_of_le (inv hpq hqQ i)
      have := cert_told hc hi m (q⁻¹ - Q⁻¹) Q⁻¹
      rw [back] at this
      exact ((lintegral_mono fun y => ENNReal.ofReal_le_ofReal (Zc y)).trans this).trans (ENNReal.ofReal_le_ofReal (by linarith))
    calc _ = ∫⁻ y, (ENNReal.ofReal (Z y) + ENNReal.ofReal (n * Z y)) ∂law m (q⁻¹ - Q⁻¹) :=
          lintegral_congr fun y => by rw [← ENNReal.ofReal_add (Z0 y) (mul_nonneg (Nat.cast_nonneg _) (Z0 y))]; congr 1; push_cast; ring
      _ = _ := lintegral_add_left Zm.ennreal_ofReal _
      _ ≤ _ := add_le_add first second
      _ = _ := by rw [loss, add_assoc]

/-- **The floor for all of these**: as `any_agent`, with the price of `t` counted beyond what `N` episodes tell for nothing. -/
theorem any_life [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {δ η : ℝ} (lf : Left f δ η) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) {l : ι → ℝ≥0} {p t : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (ht : ∀ i, 0 < t i) (m : ι → ℝ)
    (small : ∑ i, t i * p i / (p i + t i) * worth f m p i ≤ δ / 2 * cert f m p⁻¹)
    {N : ℕ} {P : ℝ} (P0 : 0 < P) (hP : P ≤ N * cert f m p⁻¹) (hPa : ∀ i, P ≤ a i * (t i - N * l i)) (L : Life a l N) : ENNReal.ofReal (η * P) ≤ loss f L m p := by
  set γ := cert f m p⁻¹ with hγ
  have γ0 : 0 < γ := by
    by_contra h
    have := mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg (α := ℝ) N) (not_lt.1 h); linarith
  have N0 : (0 : ℝ) < N := by
    rcases Nat.eq_zero_or_pos N with h | h
    · subst h; simp at hP; linarith
    · exact_mod_cast h
  have le : (p + t)⁻¹ ≤ p⁻¹ := fun i => inv_anti₀ (hp i) (le_add_of_nonneg_right zero_le)
  have back : p⁻¹ - (p + t)⁻¹ + (p + t)⁻¹ = p⁻¹ := funext fun i => tsub_add_cancel_of_le (le i)
  have hU : ∀ i, (p⁻¹ - (p + t)⁻¹) i ≠ 0 := fun i => (tsub_pos_of_lt (inv_strictAnti₀ (hp i) (lt_add_of_pos_right _ (ht i)))).ne'
  obtain ⟨Y, Ym, hY, big⟩ := lf m _ (p + t)⁻¹ hU (by
    rw [back]
    exact (held_total hc hi m hp (worth_is hc hi m hp)).2.trans ((mul_le_mul_of_nonneg_left small zero_le_two).trans (le_of_eq (by ring))))
  rw [back, ← hγ] at big hY
  set c := P / (N * γ) with hcdef
  have c0 : 0 ≤ c := by positivity
  have c1 : c ≤ 1 := by rw [hcdef, div_le_one (by positivity)]; exact hP
  have w := walk_on hc hi ha hp (N := N) (Z := fun y => c * Y y) (Q := p + t) (Ym.const_mul c) (fun y => mul_nonneg c0 (hY y).1)
    (fun y => (mul_le_of_le_one_left (hY y).1 c1).trans (hY y).2.1)
    (fun y i => by
      refine le_trans ?_ ((hPa i).trans (le_of_eq (by rw [Pi.add_apply, NNReal.coe_add]; ring)))
      calc N * (c * Y y) ≤ N * (c * γ) := by gcongr; exact (hY y).2.2
        _ = P := by rw [hcdef]; field_simp)
    L le_rfl m p 0 le_rfl le_rfl (fun i => le_add_of_nonneg_right zero_le) (fun i => by simp)
  rw [ENNReal.ofReal_zero, add_zero] at w
  refine le_trans ?_ w
  have iY : Integrable Y (law m (p⁻¹ - (p + t)⁻¹)) := (integrable_const γ).mono' Ym.aestronglyMeasurable (.of_forall fun y => by rw [Real.norm_eq_abs, abs_of_nonneg (hY y).1]; exact (hY y).2.2)
  rw [← ofReal_integral_eq_lintegral_ofReal ((iY.const_mul c).const_mul _) (.of_forall fun y => mul_nonneg N0.le (mul_nonneg c0 (hY y).1)), integral_const_mul, integral_const_mul]
  refine ENNReal.ofReal_le_ofReal ?_
  calc η * P = N * (c * (η * γ)) := by rw [hcdef]; field_simp
    _ ≤ _ := by gcongr

/-- **At rest, beside all of these**: if an episode tells of no number more than what would cost `δ / (4 d)` of an episode's certainty loss, living by the mean is within `4 d / (δ η)`. -/
theorem rest_life [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {δ η : ℝ} (δ0 : 0 < δ) (δ1 : δ ≤ 1) (η0 : 0 < η) (lf : Left f δ η) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {l : ι → ℝ≥0} {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ)
    {N : ℕ} (h : ∀ i, N * worth f m p i ≤ a i) (hl : ∀ i, a i * l i ≤ δ / (4 * Fintype.card ι) * cert f m p⁻¹) (L : Life a l N) :
    N * ENNReal.ofReal (cert f m p⁻¹) ≤ ENNReal.ofReal (4 * Fintype.card ι / (δ * η)) * loss f L m p := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d1 : 1 ≤ d := by rw [hd]; exact_mod_cast Fintype.card_pos
  have d0 : 0 < d := by linarith
  set γ := cert f m p⁻¹ with hγ
  rcases Nat.eq_zero_or_pos N with h0 | hN
  · subst h0; simp
  have N0 : (0 : ℝ) < N := by exact_mod_cast hN
  rcases (cert_nonneg hc hi m p⁻¹).eq_or_lt with h0 | γ0
  · rw [hγ, ← h0]; simp
  rw [← hγ] at γ0
  set P : ℝ := N * γ * δ / (4 * d) with hPd
  have P0 : 0 < P := by positivity
  have t0 : ∀ i, 0 < 2 * P / a i := fun i => div_pos (by linarith) (ha i)
  have key := any_life hc hi lf (fun i => (ha i).le) hp (l := l) (t := fun i => (2 * P / a i).toNNReal) (fun i => Real.toNNReal_pos.2 (t0 i)) m (N := N) (P := P) (by
      have : ∀ i ∈ univ, ((2 * P / a i).toNNReal : ℝ) * p i / (p i + (2 * P / a i).toNNReal) * worth f m p i ≤ δ / 2 * γ / d := fun i _ => by
        have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
        have S0 := (held_total (t := 0) hc hi m hp (worth_is hc hi m hp)).1 i
        rw [Real.coe_toNNReal _ (t0 i).le]
        have q := t0 i
        calc 2 * P / a i * p i / (p i + 2 * P / a i) * worth f m p i ≤ 2 * P / a i * worth f m p i := by
              refine mul_le_mul_of_nonneg_right ?_ S0
              rw [div_le_iff₀ (by positivity)]; nlinarith
          _ ≤ 2 * P / a i * (a i / N) := by
              refine mul_le_mul_of_nonneg_left ?_ q.le
              rw [le_div_iff₀ N0]; linarith [h i]
          _ = _ := by have := (ha i).ne'; rw [hPd]; field_simp; ring
      refine (sum_le_sum this).trans (le_of_eq ?_)
      rw [sum_const, card_univ, nsmul_eq_mul, ← hd, ← hγ]; field_simp) P0 (by
      rw [hPd, div_le_iff₀ (by positivity)]
      have : 0 < N * γ := by positivity
      nlinarith [mul_le_mul_of_nonneg_left δ1 this.le, mul_le_mul_of_nonneg_left d1 this.le]) (fun i => by
      rw [Real.coe_toNNReal _ (t0 i).le]; have := (ha i).ne'
      have e : a i * (2 * P / a i - N * l i) = 2 * P - N * (a i * l i) := by field_simp
      have := mul_le_mul_of_nonneg_left (hl i) N0.le
      have e2 : N * (δ / (4 * d) * γ) = P := by rw [hPd]; ring
      rw [e]; linarith) L
  calc (N : ℝ≥0∞) * ENNReal.ofReal γ = ENNReal.ofReal (4 * d / (δ * η)) * ENNReal.ofReal (η * P) := by
        rw [← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul N0.le, ← ENNReal.ofReal_mul (by positivity)]; congr 1; rw [hPd]; field_simp
    _ ≤ _ := by gcongr

/-- **`d ^ 2` in place of `d ^ 3`.** -/
theorem rest_square [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ)
    {N : ℕ} (h : ∀ i, N * worth f m p i ≤ a i) (L : Life a 0 N) :
    N * ENNReal.ofReal (cert f m p⁻¹) ≤ ENNReal.ofReal (39200 * Fintype.card ι ^ 2) * loss f L m p := by
  have d1 : (1 : ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have s1 : 1 ≤ √(Fintype.card ι : ℝ) := Real.one_le_sqrt.2 d1
  have ss : √(Fintype.card ι : ℝ) ^ 2 = Fintype.card ι := Real.sq_sqrt (by linarith)
  have := rest_life hc hi (by positivity) (by rw [div_le_one (by positivity)]; linarith) (by positivity) (left_root hc hi) ha hp m h (l := 0) (fun i => by
    simp only [Pi.zero_apply, NNReal.coe_zero, mul_zero]; exact mul_nonneg (by positivity) (cert_nonneg hc hi _ _)) L
  refine this.trans (le_of_eq ?_)
  congr 2
  set s := √(Fintype.card ι : ℝ)
  rw [← ss]; field_simp; ring

/-- No agent of the file is better than all of these: each may as well ask before it lives. -/
theorem as_life [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) : ∀ n (s : Plan ι n) (m : ι → ℝ) (p : ι → ℝ≥0), (∀ i, 0 < p i) → ∃ L : Life a 0 n, loss f L m p ≤ lose f a n s m p
  | 0, _, _, _, _ => ⟨.done, by simp [loss]⟩
  | n + 1, s, m, p, hp => by
    have pt : ∀ i, 0 < (p + s.1) i := fun i => (hp i).trans_le (le_add_of_nonneg_right zero_le)
    choose G hG using fun y => as_life hc hi ha n (s.2 y) y (p + s.1) pt
    have st : 0 ≤ ∑ i, a i * (s.1 i : ℝ) := sum_nonneg fun i _ => mul_nonneg (ha i) (s.1 i).2
    refine ⟨.ask s.1 (∑ i, a i * s.1 i) (fun i => single_le_sum (f := fun i => a i * (s.1 i : ℝ)) (fun i _ => mul_nonneg (ha i) (s.1 i).2) (mem_univ i)) fun y => .live 0 le_rfl 0 (fun _ => le_rfl) fun _ => G y, ?_⟩
    have back : mv p s.1 + (p + s.1)⁻¹ = p⁻¹ := funext fun i => tsub_add_cancel_of_le (inv_anti₀ (hp i) (le_add_of_nonneg_right zero_le))
    have mv0 : ∀ q : ι → ℝ≥0, mv q 0 = 0 := fun q => funext fun i => by simp [mv]
    simp only [loss, mv0, untold, add_zero]
    rw [lintegral_add_left (cert_meas hc hi _), lose, ENNReal.ofReal_add st (cert_nonneg hc hi _ _), add_assoc]
    refine add_le_add_right (add_le_add ?_ (lintegral_mono fun y => hG y)) _
    have := cert_told hc hi m (mv p s.1) (p + s.1)⁻¹
    rwa [back] at this

/-- `sighted_within` at `d ^ 2`. -/
theorem sighted_square [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ)
    {N : ℕ} (h : ∀ i, N * worth f m p i ≤ a i) (s s' : Plan ι N) (hs : Sighted f a N N s m p) :
    lose f a N s m p ≤ ENNReal.ofReal (39200 * Fintype.card ι ^ 2) * lose f a N s' m p := by
  obtain ⟨L, hL⟩ := as_life hc hi (fun i => (ha i).le) N s' m p hp
  rw [stays h N s hs]
  exact (rest_square hc hi ha hp m h L).trans (mul_le_mul' le_rfl hL)

/-- **Bundles**: kinds `j` of asks, one of which costs `b j` and tells `K j i` of each number `i`. If no kind is worth its price at first sight, each number's worth is below its cheapest price among them, so `rest_life` and `rest_square` hold with that price as `a i`. -/
lemma bundles {κ : Type*} {K : κ → ι → ℝ} (hK : ∀ j i, 0 ≤ K j i) {b : κ → ℝ} {S : ι → ℝ} (S0 : ∀ i, 0 ≤ S i) {N : ℕ} (h : ∀ j, N * ∑ i, K j i * S i ≤ b j) (j : κ) (i : ι) (k : 0 < K j i) : N * S i ≤ b j / K j i := by
  rw [le_div_iff₀ k]
  refine le_trans ?_ (h j)
  rw [mul_assoc]; refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  rw [mul_comm]; exact single_le_sum (f := fun i => K j i * S i) (fun i _ => mul_nonneg (hK j i) (S0 i)) (mem_univ i)

/-! ### The telling is always there, and what the floor is then -/

/-- **The floor, written out**: an agent loses at least `N` certainty losses over `6 (d + 1) · max 1 (4 (d + 1) N ∑ worth / a)`. It is above 0 wherever anything is lost at all. At rest the sum is at most `d`. -/
theorem floor_out [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ) {N : ℕ} (s : Plan ι N) :
    ENNReal.ofReal (N * cert f m p⁻¹ / (6 * (Fintype.card ι + 1) * max 1 (4 * (Fintype.card ι + 1) * (N * ∑ i, worth f m p i / a i)))) ≤ lose f a N s m p := by
  set d : ℝ := (Fintype.card ι : ℝ) with hd
  have d0 : 0 < d := by rw [hd]; exact_mod_cast Fintype.card_pos
  set γ := cert f m p⁻¹ with hγ
  set W := N * ∑ i, worth f m p i / a i with hW
  set M := max 1 (4 * (d + 1) * W) with hM
  have M1 : 1 ≤ M := le_max_left _ _
  have M0 : 0 < M := by linarith
  rcases (mul_nonneg (Nat.cast_nonneg (α := ℝ) N) (cert_nonneg hc hi m p⁻¹)).eq_or_lt with h0 | pos
  · rw [← hγ] at h0; rw [← h0, zero_div, ENNReal.ofReal_zero]; exact zero_le
  rw [← hγ] at pos
  have N0 : (0 : ℝ) < N := by
    rcases (Nat.cast_nonneg (α := ℝ) N).eq_or_lt with h | h
    · rw [← h, zero_mul] at pos; exact absurd pos (lt_irrefl _)
    · exact h
  set P := N * γ / M with hP
  have P0 : 0 < P := by positivity
  have t0 : ∀ i, 0 < P / a i := fun i => div_pos P0 (ha i)
  have S0 := (held_total (t := 0) hc hi m hp (worth_is hc hi m hp)).1
  have key := any_agent hc hi (fun i => (ha i).le) hp (t := fun i => (P / a i).toNNReal) (fun i => Real.toNNReal_pos.2 (t0 i)) m (N := N) (P := P) (by
      have : ∀ i ∈ univ, ((P / a i).toNNReal : ℝ) * p i / (p i + (P / a i).toNNReal) * worth f m p i ≤ P * (worth f m p i / a i) := fun i _ => by
        have p0 : (0 : ℝ) < p i := by exact_mod_cast hp i
        rw [Real.coe_toNNReal _ (t0 i).le]
        have q := t0 i
        calc P / a i * p i / (p i + P / a i) * worth f m p i ≤ P / a i * worth f m p i := by
              refine mul_le_mul_of_nonneg_right ?_ (S0 i)
              rw [div_le_iff₀ (by positivity)]; nlinarith
          _ = _ := by ring
      refine (sum_le_sum this).trans ?_
      rw [← mul_sum, ← hγ, ← hd, le_div_iff₀ (by positivity)]
      have e : P * (∑ i, worth f m p i / a i) * (4 * (d + 1)) = γ * (4 * (d + 1) * W / M) := by rw [hP, hW]; ring
      rw [e]; exact mul_le_of_le_one_right (cert_nonneg hc hi _ _) ((div_le_one M0).2 (le_max_right _ _))) (div_le_self pos.le M1) (fun i => by
      rw [Real.coe_toNNReal _ (t0 i).le]; have := (ha i).ne'; exact le_of_eq (by field_simp)) s
  refine le_trans (le_of_eq ?_) key
  congr 1; rw [hP, ← hd]; field_simp

/-- **A floor for the whole life**: tell any `q` for nothing first, and take the floor where that leads, in the mean. With a wide belief this is much more than the floor at the start. -/
theorem floor_ahead [Nonempty ι] (hc : ConvexOn ℝ Set.univ f) (hi : ∀ m w, Integrable f (law m w)) {a : ι → ℝ} (ha : ∀ i, 0 < a i) {p : ι → ℝ≥0} (hp : ∀ i, 0 < p i) (m : ι → ℝ) {A : Set (ι → ℝ≥0)} (hA : A.Countable) {N : ℕ} (s : Plan ι N) (hs : From A N s) (q : ι → ℝ≥0) :
    ∫⁻ y, ENNReal.ofReal (N * cert f y (p + q)⁻¹ / (6 * (Fintype.card ι + 1) * max 1 (4 * (Fintype.card ι + 1) * (N * ∑ i, worth f y (p + q) i / a i)))) ∂law m (mv p q) ≤ lose f a N s m p :=
  (lintegral_mono fun y => least_ge fun s' => floor_out hc hi ha (fun i => (hp i).trans_le (le_add_of_nonneg_right zero_le)) y s').trans
    ((told_free hc hi (fun i => (ha i).le) hA q N m p hp).trans (least_le a A N s m p hs))

/-! ### Belief not apart: no further factor `d` -/

/-- **What is told is below its price, whatever the keys.** Whitened, and turned so that the bend is diagonal with `β i`, a telling by the key `φ k` is worth `½ ∑ β i (φ k i)²` an episode. If all that is told, `x k` of each key, is worth `c / 2` by today's prices, it is below the telling `c / β i` in each direction, as a form. The file has `d` times this. -/
lemma told_below {κ : Type*} [Fintype κ] {β : ι → ℝ} (hβ : ∀ i, 0 < β i) {x : κ → ℝ} (hx : ∀ k, 0 ≤ x k) (φ : κ → ι → ℝ) {c : ℝ} (h : ∑ k, x k * ∑ i, β i * φ k i ^ 2 ≤ c) (v : ι → ℝ) :
    ∑ k, x k * (∑ i, φ k i * v i) ^ 2 ≤ ∑ i, c / β i * v i ^ 2 := by
  have one : ∀ k, (∑ i, φ k i * v i) ^ 2 ≤ (∑ i, β i * φ k i ^ 2) * ∑ i, v i ^ 2 / β i := fun k =>
    Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul univ (fun i _ => mul_nonneg (hβ i).le (sq_nonneg _)) (fun i _ => div_nonneg (sq_nonneg _) (hβ i).le) fun i _ => by have := (hβ i).ne'; exact le_of_eq (by field_simp)
  have V0 : 0 ≤ ∑ i, v i ^ 2 / β i := sum_nonneg fun i _ => div_nonneg (sq_nonneg _) (hβ i).le
  calc _ ≤ ∑ k, x k * ((∑ i, β i * φ k i ^ 2) * ∑ i, v i ^ 2 / β i) := sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (one k) (hx k)
    _ = (∑ k, x k * ∑ i, β i * φ k i ^ 2) * ∑ i, v i ^ 2 / β i := by rw [sum_mul]; exact sum_congr rfl fun k _ => by ring
    _ ≤ c * ∑ i, v i ^ 2 / β i := mul_le_mul_of_nonneg_right h V0
    _ = _ := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring

end Checks
end ByDirection
end Bamdp

#print axioms Bamdp.ByDirection.Checks.left_root
#print axioms Bamdp.ByDirection.Checks.any_life
#print axioms Bamdp.ByDirection.Checks.rest_life
#print axioms Bamdp.ByDirection.Checks.rest_square
#print axioms Bamdp.ByDirection.Checks.as_life
#print axioms Bamdp.ByDirection.Checks.sighted_square
#print axioms Bamdp.ByDirection.Checks.bundles
#print axioms Bamdp.ByDirection.Checks.floor_out
#print axioms Bamdp.ByDirection.Checks.floor_ahead
#print axioms Bamdp.ByDirection.Checks.told_below
