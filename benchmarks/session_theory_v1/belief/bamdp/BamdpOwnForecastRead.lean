import BamdpOwnForecast
import Mathlib.MeasureTheory.Integral.Bochner.SumMeasure

/-!
# Choosing by the forecast's own return and a claimed doubt

The *choice* uses only J(u) + p c(u). There are two different audits.

* `read_table` compares c with the quadratic form of the true second moment
  of the coefficient error, evaluated on **forecast** trajectories. Of
  the claim's faults only the average deficit on the comparator's ways enters; the
  price p c(a) and told less true pay on those ways stay in the bound. Neither b nor an
  upper bound on the chosen claim is needed to state this result.
* `read_lived` compares c with mean squared error on **lived** trajectories.
  It retains the constant of `one_state` and charges two signed errors.
  The chosen claim is priced at half the original multiplier.
* `clipped_rank` bounds the sum of diagonal gains by K plus clipped
  off-diagonal squares on an arbitrary finite sample of block factors, if no gain is
  above 1 (`cap`) and each diagonal cost is at most its gain (`diag`).

The audits use the true conditional law. The proofs do not estimate it.
-/

open Finset MeasureTheory ProbabilityTheory Matrix
set_option linter.unusedSectionVars false
noncomputable section
namespace Bamdp.OwnForecast.Read

variable {W U O ι d k : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O]
  [Fintype ι] [Fintype d] [Fintype k]
  {P : Kernel (W × U) O} [IsMarkovKernel P] {Q : Kernel U O} [IsMarkovKernel Q]
  {R : U × O → ℝ} {M b ζ C D p lam z : ℝ} {e : W → ι → U × O → d → ℝ}
  {A : W → Matrix d k ℝ} {φ : ι → U × O → k → ℝ} {best : W → U}
  {c : U → ℝ} {a : U}

def told (Q : Kernel U O) (R : U × O → ℝ) (u : U) : ℝ := ∫ o, R (u, o) ∂Q u

/-- A score test involving no world, posterior, true kernel or forecast error. -/
def Picks (J c : U → ℝ) (p z : ℝ) (a : U) : Prop :=
  ∀ u, J u + p * c u ≤ J a + p * c a + z

/-- Quadratic error in a fixed world on the forecast path. Its mean over an
independent world uses the single table E[AᵀA]. -/
def power (Q : Kernel U O) (A : W → Matrix d k ℝ) (φ : ι → U × O → k → ℝ)
    (v : W) (u : U) : ℝ := ∫ o, ∑ i, sq (A v *ᵥ φ i (u, o)) ∂Q u

def loss (ν : Measure W) (P : Kernel (W × U) O) (R : U × O → ℝ) (best : W → U) (a : U) : ℝ :=
  (∫ w, earns P R w (best w) ∂ν) - ∫ w, earns P R w a ∂ν

private lemma triangle (x y : d → ℝ) (h : len (x - y) ≤ ζ) : len x ≤ len y + ζ := by
  have h' := norm_add_le (WithLp.toLp 2 y : EuclideanSpace ℝ d) (WithLp.toLp 2 (x - y))
  rw [← WithLp.toLp_add, add_sub_cancel] at h'
  exact h'.trans (by unfold len at h ⊢; linarith)

private lemma earn_int (ν : Measure W) [IsProbabilityMeasure ν] (P : Kernel (W × U) O)
    [IsMarkovKernel P] (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M)
    (mb : Measurable best) : Integrable (fun w => earns P R w (best w)) ν := by
  have mf : Measurable fun x : W × U => earns P R x.1 x.2 :=
    (StronglyMeasurable.integral_kernel_prod_right' (κ := P)
      (f := fun q : (W × U) × O => R (q.1.2, q.2)) (mR.comp (by fun_prop)).stronglyMeasurable).measurable
  exact tame (mf.comp (f := fun w => (w, best w)) (by fun_prop)) (C := M) fun w =>
    mean_le _ (fun o => R (best w, o)) _ fun o => by rw [abs_of_nonneg (R0 _)]; exact R1 _

/-- The signed comparator correction is price times (true table average
minus claimed average). The only other correction is J(a) minus true pay.
Only the first-order bound of Tells is needed. -/
theorem read_table [DecidableEq k] [Nonempty ι] (ν : Measure W) [IsProbabilityMeasure ν]
    (first : ∀ w u, earns P R w u - told Q R u ≤ M / 2 * ∫ o, ∑ i, len (e w i (u, o)) ∂Q u)
    (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M) (M0 : 0 < M)
    (mφ : ∀ i j, Measurable fun x => φ i x j) (hφ : ∀ i x j, |φ i x j| ≤ C)
    (mA : ∀ i j, Measurable fun w => A w i j) (hA : ∀ w i j, |A w i j| ≤ D)
    (fit : ∀ w i x, len (e w i x - A w *ᵥ φ i x) ≤ ζ)
    (mb : Measurable best) (p0 : 0 < p) (ic : Integrable (fun w => c (best w)) ν)
    (pick : Picks (told Q R) c p z a) :
    loss ν P R best a ≤ p * c a + (told Q R a - ∫ w, earns P R w a ∂ν) + z +
      p * ((∫ v, ∫ w, power Q A φ v (best w) ∂ν ∂ν) - ∫ w, c (best w) ∂ν) +
      M * Fintype.card ι * ζ / 2 + M ^ 2 * Fintype.card k * Fintype.card ι / (16 * p) := by
  let κ : Kernel W (U × O) := (Kernel.id ×ₖ Q).comap best mb
  let τ : Measure (W × (U × O)) := ν ⊗ₘ κ
  have push {f : U × O → ℝ} (mf : Measurable f) (w : W) :
      ∫ x, f x ∂κ w = ∫ o, f (best w, o) ∂Q (best w) := by
    change ∫ x, f x ∂(Kernel.id ×ₖ Q) (best w) = _
    rw [Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod,
      integral_map (by fun_prop) mf.aestronglyMeasurable]
  have ma : ∀ i r, Measurable fun x : W × (U × O) => (A x.1 *ᵥ φ i x.2) r :=
    fun i r => Finset.measurable_sum _ fun j _ =>
      ((mA r j).comp measurable_fst).mul ((mφ i j).comp measurable_snd)
  have ba : ∀ w i x r, |(A w *ᵥ φ i x) r| ≤ Fintype.card k * (D * C) :=
    fun w i x r => mulVec_bdd hA w (hφ i x) r
  let L : W × (U × O) → ℝ := fun x => ∑ i, len (A x.1 *ᵥ φ i x.2)
  have mL : Measurable L := Finset.measurable_sum _ fun i _ => len_meas (ma i)
  have iL : Integrable L τ := integrable_finsetSum _ fun i _ =>
    tame (len_meas (ma i)) fun x => len_bdd (ba x.1 i x.2)
  have cross (v : W) :
      ∫ x, ∑ i, sq (A v *ᵥ φ i x.2) ∂τ = ∫ w, power Q A φ v (best w) ∂ν := by
    have mf (i : ι) : Measurable fun x : U × O => sq (A v *ᵥ φ i x) :=
      sq_meas fun r => (ma i r).comp (f := fun x => (v, x)) (by fun_prop)
    have hi : Integrable (fun x : W × (U × O) => ∑ i, sq (A v *ᵥ φ i x.2)) τ :=
      integrable_finsetSum _ fun i _ =>
        tame ((mf i).comp measurable_snd) fun x => sq_bdd (ba v i x.2)
    rw [Measure.integral_compProd hi]
    exact integral_congr_ae (.of_forall fun w => push (Finset.measurable_sum _ fun i _ => mf i) w)
  set H : ℝ := (Fintype.card ι : ℝ) with hH
  have H0 : 0 < H := by rw [hH]; exact_mod_cast Fintype.card_pos
  have point (w : W) : earns P R w (best w) + p * c (best w) ≤
      told Q R a + p * c a + z + M / 2 * (H * ζ + ∫ x, L (w, x) ∂κ w) := by
    have ml : Measurable fun x : U × O => L (w, x) := mL.comp (f := fun x => (w, x)) (by fun_prop)
    rw [push ml w]
    have hi : Integrable (fun o => L (w, (best w, o))) (Q (best w)) :=
      integrable_finsetSum _ fun i _ =>
        tame ((len_meas (ma i)).comp (f := fun o => (w, (best w, o))) (by fun_prop))
          fun o => len_bdd (ba w i _)
    have hl : (∫ o, ∑ i, len (e w i (best w, o)) ∂Q (best w)) ≤
        H * ζ + ∫ o, L (w, (best w, o)) ∂Q (best w) := by
      refine (integral_mono_of_nonneg (.of_forall fun o => sum_nonneg fun i _ => len_nonneg _)
        ((integrable_const (H * ζ)).add hi) (.of_forall fun o => ?_)).trans ?_
      · refine (sum_le_sum fun i _ => triangle _ _ (fit w i (best w, o))).trans (le_of_eq ?_)
        simp only [Pi.add_apply, L, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← hH]
        ring
      · simp only [Pi.add_apply]
        rw [integral_add (integrable_const _) hi]; simp
    linarith [first w (best w), pick (best w), mul_le_mul_of_nonneg_left hl (show 0 ≤ M / 2 by positivity)]
  have hi : Integrable (fun w => ∫ x, L (w, x) ∂κ w) ν := iL.integral_compProd
  have hplus : Integrable (fun w => H * ζ + ∫ x, L (w, x) ∂κ w) ν := (integrable_const _).add hi
  have av := integral_mono ((earn_int ν P mR R0 R1 mb).add (ic.const_mul p))
    ((integrable_const _).add (hplus.const_mul (M / 2))) point
  simp only [Pi.add_apply] at av
  rw [integral_add (earn_int ν P mR R0 R1 mb) (ic.const_mul p), integral_const_mul,
    integral_add (integrable_const _) (hplus.const_mul (M / 2)),
    integral_const_mul, integral_add (integrable_const _) hi, ← Measure.integral_compProd iL] at av
  simp only [integral_const, probReal_univ, one_smul] at av
  have sep := apart (τ := τ) mφ hφ mA hA (show 0 < 4 * p / (M * H) by positivity)
  have ht : τ.fst = ν := Measure.fst_compProd _ _
  rw [ht, ← hH] at sep
  simp_rw [cross] at sep
  have coeff (x : ℝ) : M / 2 * (4 * p / (M * H) * H / 2 * x +
      Fintype.card k / (2 * (4 * p / (M * H)))) =
      p * x + M ^ 2 * Fintype.card k * H / (16 * p) := by field_simp; ring
  have sep' := mul_le_mul_of_nonneg_left sep (show 0 ≤ M / 2 by positivity)
  rw [coeff] at sep'
  unfold loss
  dsimp only [L] at av
  linarith

section Lived

variable [Nonempty ι]
  (hT : Tells P Q R M e)
  (me : ∀ i r, Measurable fun x : W × (U × O) => e x.1 i x.2 r)
  (he : ∀ w i x, sq (e w i x) ≤ b ^ 2)

private def total (e : W → ι → U × O → d → ℝ) (x : W × (U × O)) : ℝ :=
  ∑ i, sq (e x.1 i x.2)

include me in
private lemma total_meas : Measurable (total e) :=
  Finset.measurable_sum _ fun i _ => sq_meas (me i)

include he in
private lemma total_bound (x : W × (U × O)) : |total e x| ≤ Fintype.card ι * b ^ 2 := by
  rw [abs_of_nonneg (show 0 ≤ total e x from sum_nonneg fun i _ => sq_nonneg' _)]
  exact (sum_le_sum fun i _ => he x.1 i x.2).trans (by simp)

include me in
private lemma off_meas (P : Kernel (W × U) O) [IsMarkovKernel P] :
    Measurable fun x : W × U => off P e x.1 x.2 :=
  (StronglyMeasurable.integral_kernel_prod_right' (κ := P)
    (f := fun q : (W × U) × O => total e (q.1.1, (q.1.2, q.2)))
    ((total_meas me).comp (by fun_prop)).stronglyMeasurable).measurable

include he in
private lemma off_bound (P : Kernel (W × U) O) [IsMarkovKernel P] (v : W) (u : U) :
    |off P e v u| ≤ Fintype.card ι * b ^ 2 :=
  mean_le _ (fun o => total e (v, (u, o))) _ fun _ => total_bound he _

include hT me he in
/-- On any way the forecast-path quadratic audit is controlled by lived error. -/
theorem power_le (b0 : 0 < b) (fit : ∀ w i x, len (e w i x - A w *ᵥ φ i x) ≤ ζ)
    (v : W) (u : U) :
    power Q A φ v u ≤ 2 * (2 + Fintype.card ι * b ^ 2) * off P e v u +
      2 * Fintype.card ι * ζ ^ 2 := by
  let S : O → ℝ := fun o => total e (v, (u, o))
  set H : ℝ := (Fintype.card ι : ℝ) with hH
  have H0 : 0 < H := by rw [hH]; exact_mod_cast Fintype.card_pos
  have hc : 0 < H * b ^ 2 := by positivity
  have ms : Measurable S := (total_meas me).comp (f := fun o => (v, (u, o))) (by fun_prop)
  have s0 (o) : 0 ≤ S o := sum_nonneg fun i _ => sq_nonneg' _
  have sb (o) : |S o| ≤ H * b ^ 2 := total_bound he _
  have hs : ∫ o, S o ∂Q u ≤ (2 + H * b ^ 2) * off P e v u := by
    have h := shift (hT.nats v u) (G := fun o => S o / (H * b ^ 2)) (ms.div_const _)
      (fun o => div_nonneg (s0 _) hc.le) (fun o => (div_le_one hc).2 ((abs_le.mp (sb o)).2))
    rw [integral_div, integral_div, div_le_iff₀ hc] at h
    change _ ≤ 2 * (off P e v u / (H * b ^ 2) + off P e v u / 2) * (H * b ^ 2) at h
    exact h.trans (le_of_eq (by field_simp))
  have each (o) (i) : sq (A v *ᵥ φ i (u, o)) ≤ 2 * sq (e v i (u, o)) + 2 * ζ ^ 2 := by
    have h := fit v i (u, o)
    have flip (x y : d → ℝ) : len (x - y) = len (y - x) := by
      rw [len, len, ← neg_sub y, WithLp.toLp_neg, norm_neg]
    rw [flip] at h
    have ht := triangle _ _ h
    rw [← len_sq, ← len_sq]
    nlinarith [len_nonneg (A v *ᵥ φ i (u, o)), sq_nonneg (len (e v i (u, o)) - ζ)]
  have hi : Integrable S (Q u) := tame ms sb
  unfold power
  refine (integral_mono_of_nonneg (.of_forall fun o => sum_nonneg fun i _ => sq_nonneg' _)
    ((hi.const_mul 2).add (integrable_const (2 * H * ζ ^ 2))) (.of_forall fun o => ?_)).trans ?_
  · refine (sum_le_sum fun i _ => each o i).trans (le_of_eq ?_)
    simp only [Pi.add_apply, S, total, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← hH,
      ← mul_sum]
    ring
  · simp only [Pi.add_apply]
    rw [integral_add (hi.const_mul _) (integrable_const _), integral_const_mul]
    simp only [integral_const, probReal_univ, one_smul]
    linarith

include hT me he in
private lemma cross_le (ν : Measure W) [IsProbabilityMeasure ν] (b0 : 0 < b)
    (fit : ∀ w i x, len (e w i x - A w *ᵥ φ i x) ≤ ζ) (mb : Measurable best) :
    (∫ v, ∫ w, power Q A φ v (best w) ∂ν ∂ν) ≤
      2 * (2 + Fintype.card ι * b ^ 2) * (∫ v, ∫ w, off P e v (best w) ∂ν ∂ν) +
      2 * Fintype.card ι * ζ ^ 2 := by
  let scale := 2 * (2 + Fintype.card ι * b ^ 2)
  let bias := 2 * Fintype.card ι * ζ ^ 2
  have avg {f g : W → ℝ} (hf : ∀ w, 0 ≤ f w) (ig : Integrable g ν)
      (h : ∀ w, f w ≤ scale * g w + bias) :
      (∫ w, f w ∂ν) ≤ scale * (∫ w, g w ∂ν) + bias := by
    refine (integral_mono_of_nonneg (.of_forall hf)
      ((ig.const_mul scale).add (integrable_const bias)) (.of_forall h)).trans (le_of_eq ?_)
    simp only [Pi.add_apply]
    rw [integral_add (ig.const_mul _) (integrable_const _), integral_const_mul]; simp
  have m : Measurable fun x : W × W => off P e x.1 (best x.2) :=
    (off_meas me P).comp (f := fun x : W × W => (x.1, best x.2)) (by fun_prop)
  have nn (v w) : 0 ≤ power Q A φ v (best w) :=
    integral_nonneg fun o => sum_nonneg fun i _ => sq_nonneg' _
  refine avg (fun v => integral_nonneg (nn v))
    (tame (m.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable fun v =>
      mean_le _ (fun w => off P e v (best w)) _ fun w => off_bound he _ _ _) fun v => ?_
  exact avg (nn v) (tame (m.comp (f := fun w => (v, w)) (by fun_prop))
    fun w => off_bound he _ _ _) fun w => power_le hT me he b0 fit v (best w)

include hT me he in
/-- The chosen return can instead be charged at any positive price times
lived prediction error. There is no second comparator correction here. -/
theorem chosen_pay (ν : Measure W) [IsProbabilityMeasure ν]
    (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M)
    (l0 : 0 < lam) (a : U) :
    told Q R a - (∫ w, earns P R w a ∂ν) ≤
      lam / 2 * (∫ w, off P e w a ∂ν) + M ^ 2 / (8 * lam) := by
  have ie := earn_int ν P mR R0 R1 (best := fun _ => a) measurable_const
  have io : Integrable (fun w => off P e w a) ν :=
    tame ((off_meas me P).comp (f := fun w => (w, a)) (by fun_prop)) fun w => off_bound he _ _ _
  have h : ∫ w, (told Q R a - earns P R w a) ∂ν ≤
      ∫ w, (lam / 2 * off P e w a + M ^ 2 / (8 * lam)) ∂ν := by
    refine integral_mono ((integrable_const _).sub ie) ((io.const_mul _).add (integrable_const _)) fun w => ?_
    have hw := (abs_le.mp (pays (hT.nats w a) (R := fun o => R (a, o)) (mR.comp (by fun_prop))
      (fun o => R0 _) (fun o => R1 _) (inv_pos.mpr l0))).2
    change told Q R a - earns P R w a ≤ _ at hw
    exact hw.trans (le_of_eq (by field_simp))
  rw [integral_sub (integrable_const _) ie, integral_add (io.const_mul _) (integrable_const _),
    integral_const_mul] at h
  simpa using h

end Lived

/-- The score uses the forecast return and half the loss multiplier times
a claimed lived doubt. Overstatement on the chosen way and understatement
on the comparator's ways enter with opposite signs. No optimism premise. -/
theorem read_lived [DecidableEq k] [Nonempty ι] (ν : Measure W) [IsProbabilityMeasure ν]
    (hT : Tells P Q R M e)
    (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M) (M0 : 0 < M)
    (me : ∀ i r, Measurable fun x : W × (U × O) => e x.1 i x.2 r)
    (he : ∀ w i x, sq (e w i x) ≤ b ^ 2) (b0 : 0 < b)
    (mφ : ∀ i j, Measurable fun x => φ i x j) (hφ : ∀ i x j, |φ i x j| ≤ C)
    (mA : ∀ i j, Measurable fun w => A w i j) (hA : ∀ w i j, |A w i j| ≤ D)
    (fit : ∀ w i x, len (e w i x - A w *ᵥ φ i x) ≤ ζ)
    (mb : Measurable best) (l0 : 0 < lam) (ic : Integrable (fun w => c (best w)) ν)
    (pick : Picks (told Q R) c (lam / 2) z a) :
    loss ν P R best a ≤ lam * (∫ v, off P e v a ∂ν) +
      owes (Fintype.card k) (Fintype.card ι) M b ζ lam + z +
      lam / 2 * ((c a - ∫ v, off P e v a ∂ν) +
        ((∫ v, ∫ w, off P e v (best w) ∂ν ∂ν) - ∫ w, c (best w) ∂ν)) := by
  set H : ℝ := (Fintype.card ι : ℝ) with hH
  set Y := 2 + H * b ^ 2 with hY
  have H0 : 0 ≤ H := by positivity
  have Y0 : 0 < Y := by positivity
  let r := lam / (4 * Y)
  have r0 : 0 < r := by unfold r; positivity
  have rescale (x : ℝ) : r * (2 * Y * x) = lam / 2 * x := by unfold r; field_simp; ring
  have choose : Picks (told Q R) (fun u => 2 * Y * c u) r z a := by
    intro u
    rw [rescale, rescale]
    exact pick u
  have h := read_table ν hT.first mR R0 R1 M0 mφ hφ mA hA fit mb r0
    (ic.const_mul (2 * Y)) choose
  have hx := cross_le hT me he ν b0 fit mb
  have hy := chosen_pay hT me he ν mR R0 R1 l0 a
  rw [← hH, ← hY] at hx
  rw [← hH, integral_const_mul, rescale] at h
  have bias : r * (2 * H * ζ ^ 2) ≤ lam * H * ζ ^ 2 / 4 := by
    have e1 : r * (2 * H * ζ ^ 2) = lam * H * ζ ^ 2 / (2 * Y) := by unfold r; field_simp; ring
    rw [e1]
    apply div_le_div_of_nonneg_left (by positivity) (by norm_num)
    rw [hY]; linarith [mul_nonneg H0 (sq_nonneg b)]
  have price : M ^ 2 * Fintype.card k * H / (16 * r) =
      M ^ 2 * Fintype.card k * H * Y / (4 * lam) := by unfold r; field_simp; ring
  rw [price, mul_sub, rescale] at h
  have hx' := mul_le_mul_of_nonneg_left hx r0.le
  rw [mul_add, rescale] at hx'
  unfold owes
  rw [← hY]
  have split : M ^ 2 * (1 + 2 * Fintype.card k * H * Y) / (8 * lam) =
      M ^ 2 / (8 * lam) + M ^ 2 * Fintype.card k * H * Y / (4 * lam) := by ring
  rw [split]
  linarith

/-! ## Clipping before taking the world and the way apart -/

section Clip

variable {I : Type*} [Fintype I] [DecidableEq k]

/-- Twice the trace of a factored matrix is bounded by its inner
dimension plus the sum of all squared entries. Use `apart` with one act
and one output coordinate, assigning equal mass to matching indices. -/
private theorem trace_cost (a b : I → k → ℝ) :
    2 * (∑ i, a i ⬝ᵥ b i) ≤ Fintype.card k + ∑ i, ∑ j, (a i ⬝ᵥ b j) ^ 2 := by
  classical
  cases isEmpty_or_nonempty I with
  | inl h => simp
  | inr h =>
    let : MeasurableSpace I := ⊤
    let : MeasurableSingletonClass I := ⟨fun _ => trivial⟩
    let μ : Measure I := (Fintype.card I : ENNReal)⁻¹ • Measure.count
    have nc : (Fintype.card I : ENNReal) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    have : IsProbabilityMeasure μ := by
      constructor
      simp [μ, Measure.count_univ, ENat.card_eq_coe_fintype_card, ENNReal.inv_mul_cancel nc]
    let τ := μ.map (fun i => (i,i))
    have md : Measurable (fun i : I => (i,i)) := by fun_prop
    have : IsProbabilityMeasure τ := (Measure.isProbabilityMeasure_map_iff md.aemeasurable).mpr inferInstance
    have fst : τ.fst = μ := by
      rw [Measure.fst, show τ = _ from rfl, Measure.map_map measurable_fst md]
      exact Measure.map_id
    set n : ℝ := (Fintype.card I : ℝ) with hn
    have n0 : 0 < n := by rw [hn]; exact_mod_cast Fintype.card_pos
    have avg (f : I → ℝ) : ∫ i, f i ∂μ = n⁻¹ * ∑ i, f i := by
      simp [μ, integral_smul_measure, hn]
    have diag (f : I × I → ℝ) : ∫ x, f x ∂τ = n⁻¹ * ∑ i, f (i,i) := by
      rw [show τ = μ.map (fun i => (i,i)) from rfl, integral_map md.aemeasurable
        (measurable_of_finite f).aestronglyMeasurable, avg]
    have bound (f : I → k → ℝ) : ∃ c, ∀ i j, |f i j| ≤ c := by
      obtain ⟨c, hc⟩ := (Set.finite_range (fun x : I × k => |f x.1 x.2|)).bddAbove
      exact ⟨c, fun i j => hc (Set.mem_range_self (i,j))⟩
    obtain ⟨C₁, b₁⟩ := bound a
    obtain ⟨C₂, b₂⟩ := bound b
    let A : I → Matrix Unit k ℝ := fun i _ => a i
    let F : Unit → I → k → ℝ := fun _ => b
    have h := apart (τ := τ) (φ := F) (A := A)
      (fun _ _ => measurable_of_finite _) (fun _ i j => b₂ i j)
      (fun _ _ => measurable_of_finite _) (fun i _ j => b₁ i j) n0
    rw [fst, diag, avg] at h
    simp_rw [diag] at h
    have len1 (x : Unit → ℝ) : len x = |x ()| := by
      have e1 : len x ^ 2 = |x ()| ^ 2 := by
        rw [len_sq, sq_abs]; simp [sq, dotProduct, pow_two]
      nlinarith [len_nonneg x, abs_nonneg (x ())]
    have sq1 (x : Unit → ℝ) : sq x = (x ()) ^ 2 := by simp [sq, dotProduct, pow_two]
    simp only [Fintype.card_unit, Nat.cast_one, mul_one, Fintype.sum_unique, len1, sq1, ← mul_sum] at h
    change n⁻¹ * ∑ i, |a i ⬝ᵥ b i| ≤ n / 2 * (n⁻¹ * (n⁻¹ * ∑ i, ∑ j,
      (a i ⬝ᵥ b j) ^ 2)) + Fintype.card k / (2 * n) at h
    field_simp at h
    linarith [sum_le_sum (s := univ) fun i _ => le_abs_self (a i ⬝ᵥ b i)]

/-- Frobenius square of the block A Bᵀ, with both factors stored by rows. -/
def blockCost (a b : d → k → ℝ) : ℝ := ∑ r, ∑ s, (a r ⬝ᵥ b s) ^ 2

/-- Trace of the same block. -/
def blockGain (a b : d → k → ℝ) : ℝ := ∑ r, a r ⬝ᵥ b r

/-- Clipped decoupling on any finite sample. A row with a large
off-diagonal block can be dropped: that block alone pays its diagonal.
For n iid pairs this gives mean gain ≤ K/n + (n-1) mean clipped
independent square. No bound on the size of an off-diagonal entry. -/
theorem clipped_rank [DecidableEq I] (a b : I → d → k → ℝ)
    (cap : ∀ i, blockGain (a i) (b i) ≤ 1)
    (diag : ∀ i, blockCost (a i) (b i) ≤ blockGain (a i) (b i)) :
    ∑ i, blockGain (a i) (b i) ≤ Fintype.card k +
      ∑ i, ∑ j ∈ univ.erase i, min 1 (blockCost (a i) (b j)) := by
  classical
  let good (i : I) := ∀ j, j ≠ i → blockCost (a i) (b j) ≤ 1
  let a' (i : I) := if good i then a i else 0
  have h := trace_cost (fun x : I × d => a' x.1 x.2) (fun x => b x.1 x.2)
  simp only [Fintype.sum_prod_type] at h
  have rows (i : I) :
      (∑ r, ∑ j, ∑ s, (a' i r ⬝ᵥ b j s) ^ 2) = ∑ j, blockCost (a' i) (b j) := by
    rw [sum_comm]; rfl
  simp_rw [rows] at h
  change 2 * (∑ i, blockGain (a' i) (b i)) ≤
    Fintype.card k + ∑ i, ∑ j, blockCost (a' i) (b j) at h
  have each (i : I) : blockGain (a i) (b i) ≤
      2 * blockGain (a' i) (b i) - (∑ j, blockCost (a' i) (b j)) +
      ∑ j ∈ univ.erase i, min 1 (blockCost (a i) (b j)) := by
    by_cases hi : good i
    · have he : (∑ j ∈ univ.erase i, min 1 (blockCost (a i) (b j))) =
          ∑ j ∈ univ.erase i, blockCost (a i) (b j) :=
        sum_congr rfl fun j hj => min_eq_right (hi j (mem_erase.mp hj).1)
      rw [show a' i = a i from ite_eq_left hi, he,
        ← sum_erase_add _ (fun j => blockCost (a i) (b j)) (mem_univ i)]
      linarith [diag i]
    · rw [show a' i = 0 from ite_eq_right hi]
      have zero (j : I) : blockCost (0 : d → k → ℝ) (b j) = 0 := by simp [blockCost]
      have zg : blockGain (0 : d → k → ℝ) (b i) = 0 := by simp [blockGain]
      simp only [zero, zg, sum_const_zero, mul_zero, sub_zero, zero_add]
      unfold good at hi
      push Not at hi
      obtain ⟨j, hj, big⟩ := hi
      refine (cap i).trans ?_
      calc
        (1 : ℝ) = min 1 (blockCost (a i) (b j)) := (min_eq_left big.le).symm
        _ ≤ _ := single_le_sum (f := fun j => min 1 (blockCost (a i) (b j)))
          (fun j _ => le_min zero_le_one (sum_nonneg fun r _ => sum_nonneg fun s _ => sq_nonneg _))
          (mem_erase.mpr ⟨hj, mem_univ j⟩)
  have hv := sum_le_sum (s := univ) fun i _ => each i
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum] at hv
  linarith

end Clip
end Bamdp.OwnForecast.Read

#print axioms Bamdp.OwnForecast.Read.read_table
#print axioms Bamdp.OwnForecast.Read.read_lived
#print axioms Bamdp.OwnForecast.Read.clipped_rank
