import Instances
import Mathlib.MeasureTheory.Integral.MeanInequalities

/-! # How much coverage is enough -/

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped NNReal ENNReal RealInnerProductSpace

namespace Necessity

/-! ### Gaussian tools -/

/-- Two laws on `A → ℝ` agree if all their one-dimensional projections agree. -/
lemma cramer_wold {A : Type*} [Fintype A] {μ ν : Measure (A → ℝ)} [IsFiniteMeasure μ] [IsFiniteMeasure ν]
    (h : ∀ t : A → ℝ, μ.map (fun w => t ⬝ᵥ w) = ν.map (fun w => t ⬝ᵥ w)) : μ = ν := by
  classical
  refine Measure.ext_of_charFunDual ?_
  funext L
  have e : (L : (A → ℝ) → ℝ) = fun w => (fun a => L (Pi.single a 1)) ⬝ᵥ w := by
    funext w
    have : w = ∑ a, w a • Pi.single a (1 : ℝ) := by
      ext b; simp [Finset.sum_apply, Pi.single_apply]
    conv_lhs => rw [this]
    rw [map_sum]; simp [dotProduct, mul_comm]
  rw [charFunDual_eq_charFun_map_one, charFunDual_eq_charFun_map_one, e, h]

/-- Total variation between `N(0,s)` and its shift by `a`, as an integral of densities. -/
lemma tv_shift {s : ℝ≥0} (hs : s ≠ 0) {a : ℝ} (ha : 0 ≤ a) :
    ∫ x, |gaussianPDFReal a s x - gaussianPDFReal 0 s x| ≤ 2 * a / √(2 * Real.pi * s) := by
  set f := fun x => gaussianPDFReal a s x - gaussianPDFReal 0 s x with hf
  have i1 := integrable_gaussianPDFReal a s
  have i0 := integrable_gaussianPDFReal 0 s
  have hfi : Integrable f := i1.sub i0
  have hs' : (0 : ℝ) < s := by positivity
  have pos : ∀ x ∈ Set.Ioi (a / 2), |f x| = f x := by
    intro x hx
    refine abs_of_nonneg (sub_nonneg.2 ?_)
    unfold gaussianPDFReal
    have h1 : a / 2 < x := hx
    have h2 : (x - a) ^ 2 ≤ (x - 0) ^ 2 := by nlinarith
    gcongr _ * Real.exp (-?_ / _)
  have neg : ∀ x ∈ (Set.Ioi (a / 2))ᶜ, |f x| = -f x := by
    intro x hx
    refine abs_of_nonpos (sub_nonpos.2 ?_)
    unfold gaussianPDFReal
    have h1 : x ≤ a / 2 := by simpa using hx
    have h2 : (x - 0) ^ 2 ≤ (x - a) ^ 2 := by nlinarith
    gcongr _ * Real.exp (-?_ / _)
  have h0 : ∫ x, f x = 0 := by
    rw [hf, integral_sub i1 i0, integral_gaussianPDFReal_eq_one a hs, integral_gaussianPDFReal_eq_one 0 hs, sub_self]
  have split := integral_add_compl (s := Set.Ioi (a / 2)) measurableSet_Ioi hfi
  have hset : ∀ (c m : ℝ), ∫ x in Set.Ioi c, gaussianPDFReal m s x = (gaussianReal m s).real (Set.Ioi c) := by
    intro c m
    rw [measureReal_def, gaussianReal_apply_eq_integral m hs, ENNReal.toReal_ofReal]
    exact integral_nonneg fun x => gaussianPDFReal_nonneg _ _ _
  have hshift : (gaussianReal a s).real (Set.Ioi (a / 2)) = (gaussianReal 0 s).real (Set.Ioi (-(a / 2))) := by
    have h := gaussianReal_map_add_const (μ := 0) (v := s) a
    rw [zero_add] at h
    rw [← h, measureReal_def, Measure.map_apply (by fun_prop) measurableSet_Ioi, measureReal_def]
    congr 2; ext x; simp only [Set.mem_preimage, Set.mem_Ioi]; constructor <;> intro h <;> linarith
  have hdiff : (gaussianReal 0 s).real (Set.Ioi (-(a / 2))) - (gaussianReal 0 s).real (Set.Ioi (a / 2)) =
      (gaussianReal 0 s).real (Set.Ioc (-(a / 2)) (a / 2)) := by
    rw [← measureReal_sdiff (Set.Ioi_subset_Ioi (by linarith)) measurableSet_Ioi, Set.Ioi_sdiff_Ioi]
  have hbound : (gaussianReal 0 s).real (Set.Ioc (-(a / 2)) (a / 2)) ≤ a * (√(2 * Real.pi * s))⁻¹ := by
    rw [measureReal_def, gaussianReal_apply_eq_integral 0 hs, ENNReal.toReal_ofReal
      (integral_nonneg fun x => gaussianPDFReal_nonneg _ _ _)]
    calc _ ≤ ∫ _x in Set.Ioc (-(a / 2)) (a / 2), (√(2 * Real.pi * s))⁻¹ := by
          refine integral_mono i0.integrableOn (show Integrable (fun _ => (√(2 * Real.pi * s))⁻¹) _ from integrable_const _) fun x => ?_
          unfold gaussianPDFReal
          calc _ ≤ (√(2 * Real.pi * s))⁻¹ * 1 := by
                gcongr
                rw [Real.exp_le_one_iff, neg_div]
                have : 0 ≤ (x - 0) ^ 2 / (2 * s) := by positivity
                linarith
            _ = _ := mul_one _
      _ = _ := by simp; left; linarith
  calc ∫ x, |f x| = (∫ x in Set.Ioi (a / 2), |f x|) + ∫ x in (Set.Ioi (a / 2))ᶜ, |f x| :=
        (integral_add_compl measurableSet_Ioi hfi.abs).symm
    _ = (∫ x in Set.Ioi (a / 2), f x) + ∫ x in (Set.Ioi (a / 2))ᶜ, -f x := by
        rw [setIntegral_congr_fun measurableSet_Ioi pos, setIntegral_congr_fun measurableSet_Ioi.compl neg]
    _ = 2 * ∫ x in Set.Ioi (a / 2), f x := by rw [integral_neg]; linarith
    _ = 2 * (gaussianReal 0 s).real (Set.Ioc (-(a / 2)) (a / 2)) := by
        rw [hf, integral_sub i1.integrableOn i0.integrableOn, hset, hset, hshift, hdiff]
    _ ≤ 2 * (a * (√(2 * Real.pi * s))⁻¹) := by gcongr
    _ = _ := by field_simp

lemma shift_one {s : ℝ≥0} (hs : s ≠ 0) {a : ℝ} (ha : 0 ≤ a) {g : ℝ → ℝ} (hg : Measurable g) {B : ℝ}
    (hB : ∀ x, |g x| ≤ B) :
    |∫ w, g (w + a) ∂gaussianReal 0 s - ∫ w, g w ∂gaussianReal 0 s| ≤ B * (2 * a / √(2 * Real.pi * s)) := by
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have h := gaussianReal_map_add_const (μ := 0) (v := s) a
  rw [zero_add] at h
  have e : ∫ w, g (w + a) ∂gaussianReal 0 s = ∫ w, g w ∂gaussianReal a s := by
    rw [← h, integral_map (by fun_prop) hg.aestronglyMeasurable]
  have ii : ∀ m, Integrable fun x => gaussianPDFReal m s x • g x := fun m => by
    simp only [smul_eq_mul]
    exact (integrable_gaussianPDFReal m s).mul_bdd (c := B) hg.aestronglyMeasurable (.of_forall fun x => by simpa using hB x)
  rw [e, integral_gaussianReal_eq_integral_smul hs, integral_gaussianReal_eq_integral_smul hs, ← integral_sub (ii a) (ii 0)]
  have i := ((integrable_gaussianPDFReal a s).sub (integrable_gaussianPDFReal 0 s)).abs
  calc _ ≤ ∫ x, |gaussianPDFReal a s x • g x - gaussianPDFReal 0 s x • g x| := abs_integral_le_integral_abs
    _ ≤ ∫ x, |gaussianPDFReal a s x - gaussianPDFReal 0 s x| * B := by
        refine integral_mono ((ii a).sub (ii 0)).abs (i.mul_const B) fun x => ?_
        simp only [smul_eq_mul]
        rw [← sub_mul, abs_mul]; gcongr; exact hB x
    _ = (∫ x, |gaussianPDFReal a s x - gaussianPDFReal 0 s x|) * B := integral_mul_const _ _
    _ ≤ _ := by rw [mul_comm]; gcongr; exact tv_shift hs ha

section Vec
variable {I : Type*} [Fintype I]

noncomputable def white (I : Type*) [Fintype I] (s : ℝ≥0) : Measure (I → ℝ) := Measure.pi fun _ => gaussianReal 0 s

instance (s : ℝ≥0) : IsProbabilityMeasure (white I s) := by unfold white; infer_instance

lemma white_proj (s : ℝ≥0) (t : I → ℝ) :
    (white I s).map (fun w => t ⬝ᵥ w) = gaussianReal 0 (s * (t ⬝ᵥ t).toNNReal) := by
  have mp : ∀ i, MeasurePreserving (fun w : I → ℝ => w i) (white I s) (gaussianReal 0 s) := fun i =>
    measurePreserving_eval (fun _ : I => gaussianReal 0 s) i
  have hi : iIndepFun (fun (i : I) (w : I → ℝ) => w i) (white I s) :=
    iIndepFun_pi (μ := fun _ : I => gaussianReal 0 s) (X := fun _ (x : ℝ) => x) fun i => aemeasurable_id
  have lw : ∀ i, MemLp (fun w : I → ℝ => w i) 2 (white I s) := fun i =>
    (memLp_id_gaussianReal (μ := 0) (v := s) 2).comp_measurePreserving (mp i)
  have hg : HasGaussianLaw (fun w (i : I) => (w i : ℝ)) (white I s) :=
    hi.hasGaussianLaw fun i => HasLaw.hasGaussianLaw (μ := gaussianReal 0 s) (mp i).hasLaw
  have g1 : HasGaussianLaw (fun w : I → ℝ => t ⬝ᵥ w) (white I s) := by
    have := hg.map_fun (∑ i, t i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : I => ℝ) i)
    convert this using 2 with w
    simp [dotProduct, _root_.sum_apply]
  have e0 : ∀ i, ∫ w : I → ℝ, w i ∂white I s = 0 := fun i => by
    calc ∫ w : I → ℝ, w i ∂white I s = ∫ x, x ∂((white I s).map fun w => w i) :=
          (integral_map (mp i).measurable.aemeasurable (f := fun x : ℝ => x) (by fun_prop)).symm
      _ = 0 := by rw [(mp i).map_eq]; simp
  have m0 : ∫ w, t ⬝ᵥ w ∂white I s = 0 := by
    simp only [dotProduct]
    rw [integral_finsetSum _ fun i _ => ((lw i).integrable (by norm_num)).const_mul _]
    simp [integral_const_mul, e0]
  have v0 : Var[fun w : I → ℝ => t ⬝ᵥ w; white I s] = s * (t ⬝ᵥ t) := by
    have h := IndepFun.variance_sum (μ := white I s) (s := (univ : Finset I)) (X := fun i w => t i * w i)
      (fun i _ => (lw i).const_mul _) fun i _ k _ hik =>
        (hi.indepFun hik).comp (measurable_const_mul (t i)) (measurable_const_mul (t k))
    have e : (fun w : I → ℝ => t ⬝ᵥ w) = ∑ i, fun w : I → ℝ => t i * w i := by funext w; simp [dotProduct]
    rw [e, h]
    have : ∀ i, Var[fun w : I → ℝ => t i * w i; white I s] = t i ^ 2 * s := fun i => by
      rw [variance_const_mul]; congr 1
      have h := (mp i).variance_fun_comp (f := fun x : ℝ => x) (by fun_prop)
      simpa using h
    simp only [this, dotProduct, mul_sum]
    exact sum_congr rfl fun i _ => by ring
  rw [g1.map_eq_gaussianReal, m0, v0]
  congr 1
  rw [Real.toNNReal_mul (NNReal.coe_nonneg s), Real.toNNReal_coe]

/-- Redraw the component along `d`. -/
noncomputable def redraw (d : I → ℝ) (p : (I → ℝ) × ℝ) : I → ℝ :=
  p.1 - ((d ⬝ᵥ p.1) / (d ⬝ᵥ d)) • d + (p.2 / √(d ⬝ᵥ d)) • d

lemma redraw_law (s : ℝ≥0) {d : I → ℝ} (hd : 0 < d ⬝ᵥ d) :
    ((white I s).prod (gaussianReal 0 s)).map (redraw d) = white I s := by
  have hm : Measurable (redraw d) := by
    refine Measurable.of_eval fun i => ?_
    simp only [redraw, dotProduct, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
  have hP := Measure.isProbabilityMeasure_map_iff (μ := (white I s).prod (gaussianReal 0 s)) hm.aemeasurable |>.2 inferInstance
  refine cramer_wold fun t => ?_
  have hdot : Measurable fun w : I → ℝ => t ⬝ᵥ w := by simp only [dotProduct]; fun_prop
  rw [white_proj, Measure.map_map hdot hm]
  set D := d ⬝ᵥ d with hD
  set t' : I → ℝ := t - ((t ⬝ᵥ d) / D) • d with ht'
  set c := (t ⬝ᵥ d) / √D with hc
  have e : (fun w => t ⬝ᵥ w) ∘ redraw d = fun p => t' ⬝ᵥ p.1 + c * p.2 := by
    funext p
    simp only [Function.comp, redraw, ht', hc, dotProduct_add, dotProduct_sub, dotProduct_smul, sub_dotProduct,
      smul_dotProduct, smul_eq_mul, ← hD]
    ring
  have hsD : √D * √D = D := Real.mul_self_sqrt hd.le
  have hsD0 : √D ≠ 0 := by positivity
  have hnorm : t' ⬝ᵥ t' + c ^ 2 = t ⬝ᵥ t := by
    simp only [ht', hc, dotProduct_sub, dotProduct_smul, sub_dotProduct, smul_dotProduct, smul_eq_mul, ← hD, div_pow,
      Real.sq_sqrt hd.le, dotProduct_comm d t]
    field_simp; ring
  have hdot' : Measurable fun w : I → ℝ => t' ⬝ᵥ w := by simp only [dotProduct]; fun_prop
  have l1 : HasLaw (fun p : (I → ℝ) × ℝ => t' ⬝ᵥ p.1) (gaussianReal 0 (s * (t' ⬝ᵥ t').toNNReal))
      ((white I s).prod (gaussianReal 0 s)) := by
    refine ⟨(hdot'.comp measurable_fst).aemeasurable, ?_⟩
    rw [← white_proj, show (fun p : (I → ℝ) × ℝ => t' ⬝ᵥ p.1) = (fun w => t' ⬝ᵥ w) ∘ Prod.fst from rfl,
      ← Measure.map_map hdot' measurable_fst, measurePreserving_fst.map_eq]
  have l2 : HasLaw (fun p : (I → ℝ) × ℝ => c * p.2) (gaussianReal 0 (NNReal.mk (c ^ 2) (sq_nonneg c) * s))
      ((white I s).prod (gaussianReal 0 s)) := by
    have := gaussianReal_const_mul (measurePreserving_snd (μ := white I s) (ν := gaussianReal 0 s)).hasLaw c
    simpa using this
  have ind : IndepFun (fun p : (I → ℝ) × ℝ => t' ⬝ᵥ p.1) (fun p => c * p.2) ((white I s).prod (gaussianReal 0 s)) :=
    indepFun_prod hdot' (measurable_const_mul c)
  have := gaussianReal_add_gaussianReal_of_indepFun ind l1 l2
  rw [e]
  refine this.trans ?_
  congr 1
  · simp
  · ext
    have h1 : 0 ≤ t' ⬝ᵥ t' := by simpa using dotProduct_star_self_nonneg t'
    have h2 : 0 ≤ t ⬝ᵥ t := by simpa using dotProduct_star_self_nonneg t
    push_cast
    rw [Real.coe_toNNReal _ h1, Real.coe_toNNReal _ h2, ← hnorm]
    show (s : ℝ) * (t' ⬝ᵥ t') + c ^ 2 * s = _
    ring

/-- **Shifting white noise is invisible up to `|d| / sqrt(s)`.** -/
lemma shift_white {s : ℝ≥0} (hs : s ≠ 0) (d : I → ℝ) {G : (I → ℝ) → ℝ} (hG : Measurable G) {B : ℝ}
    (hB : ∀ x, |G x| ≤ B) :
    |∫ ε, G (ε + d) ∂white I s - ∫ ε, G ε ∂white I s| ≤ B * √(2 * (d ⬝ᵥ d) / (Real.pi * s)) := by
  have hdd : 0 ≤ d ⬝ᵥ d := by simpa using dotProduct_star_self_nonneg d
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  rcases hdd.eq_or_lt with h0 | hd
  · have : d = 0 := by simpa using dotProduct_self_eq_zero.1 h0.symm
    subst this; simp
  have hs' : (0 : ℝ) < s := by positivity
  have hm : Measurable (redraw d) := by
    refine Measurable.of_eval fun i => ?_
    simp only [redraw, dotProduct, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; fun_prop
  set D := d ⬝ᵥ d with hD
  set a := √D with ha
  have ha0 : 0 < a := Real.sqrt_pos.2 hd
  have key : ∀ G' : (I → ℝ) → ℝ, Measurable G' → (∀ x, |G' x| ≤ B) →
      ∫ ε, G' ε ∂white I s = ∫ ε, ∫ w, G' (redraw d (ε, w)) ∂gaussianReal 0 s ∂white I s := by
    intro G' hG' hB'
    conv_lhs => rw [← redraw_law s hd]
    rw [integral_map hm.aemeasurable hG'.aestronglyMeasurable]
    refine integral_prod _ (Integrable.of_bound (C := B) (hG'.comp hm).aestronglyMeasurable (.of_forall fun p => ?_))
    simpa using hB' _
  have hGd : Measurable fun ε => G (ε + d) := hG.comp (measurable_add_const d)
  have hstep : ∀ ε w, redraw d (ε, w) + d = redraw d (ε, w + a) := by
    intro ε w
    simp only [redraw, ← hD, ← ha]
    rw [add_div, div_self ha0.ne', add_smul, one_smul]; abel
  rw [key _ hGd fun x => hB _, key G hG hB, ← integral_sub]
  · have : ∀ ε, |∫ w, G (redraw d (ε, w) + d) ∂gaussianReal 0 s - ∫ w, G (redraw d (ε, w)) ∂gaussianReal 0 s| ≤
        B * (2 * a / √(2 * Real.pi * s)) := by
      intro ε
      simp only [hstep]
      exact shift_one hs ha0.le (g := fun w => G (redraw d (ε, w)))
        (hG.comp (hm.comp (measurable_const.prodMk measurable_id))) fun w => hB _
    refine (abs_integral_le_integral_abs).trans ((integral_mono_of_nonneg (.of_forall fun _ => abs_nonneg _)
      (integrable_const _) (.of_forall this)).trans ?_)
    rw [integral_const]
    simp only [probReal_univ, one_smul]
    gcongr
    refine Real.le_sqrt_of_sq_le ?_
    rw [div_pow, mul_pow, ha, Real.sq_sqrt hd.le, Real.sq_sqrt (by positivity)]
    apply le_of_eq; field_simp
  · exact (Integrable.of_bound (C := B) (hGd.comp hm).aestronglyMeasurable
      (.of_forall fun p => by simpa using hB _)).integral_prod_left
  · exact (Integrable.of_bound (C := B) (hG.comp hm).aestronglyMeasurable
      (.of_forall fun p => by simpa using hB _)).integral_prod_left

end Vec
/-! ### Value of a policy when part of the belief is dropped -/

section Drop
variable {A : Type*} [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A]

omit [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma hist_congr (π : Policy A) {Y Y' : ℕ → A → ℝ} (t : ℕ) (h : ∀ s < t, Y s = Y' s) : hist π Y t = hist π Y' t := by
  induction t with
  | zero => rfl
  | succ t ih => simp only [hist, ih fun s hs => h s (hs.trans (Nat.lt_succ_self t)), h t (Nat.lt_succ_self t)]

omit [Fintype A] [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma earned_congr (π : Policy A) (θ : A → ℝ) {Y Y' : ℕ → A → ℝ} (H : ℕ) (h : ∀ s < H, Y s = Y' s) :
    earned π θ Y H = earned π θ Y' H := by
  refine sum_congr rfl fun t ht => ?_
  unfold act
  rw [hist_congr π t fun s hs => h s (hs.trans (mem_range.1 ht))]

omit [MeasurableSpace A] [DiscreteMeasurableSpace A] in
lemma abs_earned_le_sqrt (π : Policy A) (θ : A → ℝ) (Y : ℕ → A → ℝ) (H : ℕ) : |earned π θ Y H| ≤ H * √(∑ a, θ a ^ 2) := by
  unfold earned
  refine (abs_sum_le_sum_abs _ _).trans ?_
  calc ∑ t ∈ range H, |θ (act π Y t)| ≤ ∑ _t ∈ range H, √(∑ a, θ a ^ 2) := sum_le_sum fun t _ =>
        Real.abs_le_sqrt (single_le_sum (f := fun a => θ a ^ 2) (fun a _ => sq_nonneg _) (mem_univ _))
    _ = _ := by simp

/-- For one world `θ = θ' + δ`: reading rewards as if `δ` were absent changes the return by at most this much. -/
lemma earned_shift {σ : ℝ≥0} (hσ : σ ≠ 0) (H : ℕ) {π : Policy A} (hπ : Meas π) (θ' δ : A → ℝ) :
    |∫ ε, earned π (θ' + δ) (table (θ' + δ) H ε) H ∂noise A H σ - ∫ ε, earned π (θ' + δ) (table θ' H ε) H ∂noise A H σ| ≤
      H * √(2 * H / (Real.pi * σ)) * (√(∑ a, (θ' + δ) a ^ 2) * √(∑ a, δ a ^ 2)) := by
  have hG : Measurable fun ε : Fin H × A → ℝ => earned π (θ' + δ) (table θ' H ε) H :=
    measurable_earned hπ measurable_const ((measurable_table H).comp (measurable_const.prodMk measurable_id)) H
  have h := shift_white hσ (fun i : Fin H × A => δ i.2) hG (fun ε => abs_earned_le_sqrt π (θ' + δ) _ H)
  have e : ∀ ε : Fin H × A → ℝ, earned π (θ' + δ) (table θ' H (ε + fun i => δ i.2)) H =
      earned π (θ' + δ) (table (θ' + δ) H ε) H := fun ε => earned_congr _ _ _ fun s hs => by
    funext a; simp [table, hs]; ring
  have e2 : (fun i : Fin H × A => δ i.2) ⬝ᵥ (fun i => δ i.2) = H * ∑ a, δ a ^ 2 := by
    simp only [dotProduct, Fintype.sum_prod_type]; simp [sq]
  simp only [e, e2] at h
  refine h.trans (le_of_eq ?_)
  rw [show 2 * (H * ∑ a, δ a ^ 2) / (Real.pi * σ) = 2 * H / (Real.pi * σ) * ∑ a, δ a ^ 2 by ring,
    Real.sqrt_mul (by positivity)]
  ring

/-- **Dropping a zero-mean independent part `δ` of the belief.** `Q1` is what the memory keeps, `Q2` the law of what it
drops (any law, not only Gaussian). Every policy's value moves by at most
`H * sqrt(2H/(πσ)) * sqrt(E|θ|²) * sqrt(E|δ|²)`. -/
theorem value_drop (Q1 Q2 : Measure (A → ℝ)) [IsProbabilityMeasure Q1] [IsProbabilityMeasure Q2] {σ : ℝ≥0} (hσ : σ ≠ 0)
    (H : ℕ) {π : Policy A} (hπ : Meas π) (h1 : ∀ a, MemLp (fun θ : A → ℝ => θ a) 2 Q1)
    (h2 : ∀ a, MemLp (fun θ : A → ℝ => θ a) 2 Q2) (h0 : ∀ a, ∫ θ, θ a ∂Q2 = 0) :
    |value ((Q1.prod Q2).map fun p => p.1 + p.2) σ H π - value Q1 σ H π| ≤
      H * √(2 * H / (Real.pi * σ)) * (√(∫ θ, ∑ a, θ a ^ 2 ∂(Q1.prod Q2).map fun p => p.1 + p.2) *
        √(∫ δ, ∑ a, δ a ^ 2 ∂Q2)) := by
  have hadd : Measurable fun p : (A → ℝ) × (A → ℝ) => p.1 + p.2 := measurable_fst.add measurable_snd
  have hP := (Measure.isProbabilityMeasure_map_iff (μ := Q1.prod Q2) hadd.aemeasurable).2 inferInstance
  set R := (Q1.prod Q2).prod (noise A H σ) with hR
  have mf : MeasurePreserving (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => p.1.1) R Q1 :=
    measurePreserving_fst.comp measurePreserving_fst
  have ms : MeasurePreserving (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => p.1.2) R Q2 :=
    measurePreserving_snd.comp measurePreserving_fst
  have i1 : ∀ a, Integrable (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => p.1.1 a) R := fun a =>
    mf.integrable_comp_of_integrable ((h1 a).integrable (by norm_num))
  have i2 : ∀ a, Integrable (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => p.1.2 a) R := fun a =>
    ms.integrable_comp_of_integrable ((h2 a).integrable (by norm_num))
  have i12 : ∀ a, Integrable (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => (p.1.1 + p.1.2) a) R := fun a =>
    (i1 a).add (i2 a)
  -- the true value
  let F : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) → ℝ :=
    fun p => earned π (p.1.1 + p.1.2) (table (p.1.1 + p.1.2) H p.2) H
  let F' : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) → ℝ := fun p => earned π (p.1.1 + p.1.2) (table p.1.1 H p.2) H
  have madd : Measurable fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => p.1.1 + p.1.2 := hadd.comp measurable_fst
  have mt1 : Measurable fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => table p.1.1 H p.2 :=
    (measurable_table H).comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
  have iF : Integrable F R := integrable_earned hπ madd ((measurable_table H).comp (madd.prodMk measurable_snd)) H i12
  have iF' : Integrable F' R := integrable_earned hπ madd mt1 H i12
  have v1 : value ((Q1.prod Q2).map fun p => p.1 + p.2) σ H π = ∫ p, F p ∂R := by
    have mp : MeasurePreserving (Prod.map (fun p : (A → ℝ) × (A → ℝ) => p.1 + p.2) id) R
        (((Q1.prod Q2).map fun p => p.1 + p.2).prod (noise A H σ)) :=
      MeasurePreserving.prod ⟨hadd, rfl⟩ (MeasurePreserving.id _)
    unfold value
    rw [← mp.map_eq, integral_map mp.measurable.aemeasurable]
    · rfl
    · exact (measurable_earned hπ measurable_fst (measurable_table H) H).aestronglyMeasurable
  -- the dropped part averages out when it is not seen
  have v2 : value Q1 σ H π = ∫ p, F' p ∂R := by
    have mp : MeasurePreserving (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => (p.1.1, p.2)) R
        (Q1.prod (noise A H σ)) := by
      have : MeasurePreserving (Prod.map (Prod.fst : (A → ℝ) × (A → ℝ) → (A → ℝ)) (id : (Fin H × A → ℝ) → _)) R
        (Q1.prod (noise A H σ)) := measurePreserving_fst.prod (MeasurePreserving.id _)
      exact this
    have hsplit : ∀ p, F' p = earned π p.1.1 (table p.1.1 H p.2) H + earned π p.1.2 (table p.1.1 H p.2) H := fun p => by
      simp only [F', earned, Pi.add_apply, sum_add_distrib]
    have ia : Integrable (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => earned π p.1.1 (table p.1.1 H p.2) H) R :=
      integrable_earned hπ (measurable_fst.comp measurable_fst) mt1 H i1
    have ib : Integrable (fun p : ((A → ℝ) × (A → ℝ)) × (Fin H × A → ℝ) => earned π p.1.2 (table p.1.1 H p.2) H) R :=
      integrable_earned hπ (measurable_snd.comp measurable_fst) mt1 H i2
    have zero : ∫ p, earned π p.1.2 (table p.1.1 H p.2) H ∂R = 0 := by
      rw [hR, integral_prod_symm _ ib]
      refine integral_eq_zero_of_ae (.of_forall fun ε => ?_)
      have key : ∀ θ : A → ℝ, ∫ δ, earned π δ (table θ H ε) H ∂Q2 = 0 := fun θ => by
        unfold earned
        rw [integral_finsetSum _ fun t _ => (h2 _).integrable (by norm_num)]
        exact sum_eq_zero fun t _ => h0 _
      by_cases hi : Integrable (fun p : (A → ℝ) × (A → ℝ) => earned π p.2 (table p.1 H ε) H) (Q1.prod Q2)
      · simp only [Pi.zero_apply]; rw [integral_prod _ hi]; simp [key]
      · simp only [Pi.zero_apply]; exact integral_undef hi
    simp_rw [hsplit]
    rw [integral_add ia ib, zero, add_zero]
    unfold value
    rw [← mp.map_eq, integral_map mp.measurable.aemeasurable]
    exact (measurable_earned hπ measurable_fst (measurable_table H) H).aestronglyMeasurable
  have sq12 : ∀ a, MemLp (fun p : (A → ℝ) × (A → ℝ) => (p.1 + p.2) a) 2 (Q1.prod Q2) := fun a =>
    ((h1 a).comp_measurePreserving measurePreserving_fst).add ((h2 a).comp_measurePreserving measurePreserving_snd)
  have iT : Integrable (fun p : (A → ℝ) × (A → ℝ) => ∑ a, (p.1 + p.2) a ^ 2) (Q1.prod Q2) :=
    integrable_finsetSum _ fun a _ => (sq12 a).integrable_sq
  have iD : Integrable (fun p : (A → ℝ) × (A → ℝ) => ∑ a, p.2 a ^ 2) (Q1.prod Q2) :=
    integrable_finsetSum _ fun a _ => ((h2 a).comp_measurePreserving measurePreserving_snd).integrable_sq
  have mT : Measurable fun p : (A → ℝ) × (A → ℝ) => √(∑ a, (p.1 + p.2) a ^ 2) := by
    simp only [Pi.add_apply]; fun_prop
  have mD : Measurable fun p : (A → ℝ) × (A → ℝ) => √(∑ a, p.2 a ^ 2) := by fun_prop
  have lT : MemLp (fun p : (A → ℝ) × (A → ℝ) => √(∑ a, (p.1 + p.2) a ^ 2)) 2 (Q1.prod Q2) := by
    refine (memLp_two_iff_integrable_sq mT.aestronglyMeasurable).2 (iT.congr (.of_forall fun p => ?_))
    exact (Real.sq_sqrt (sum_nonneg fun a _ => sq_nonneg _)).symm
  have lD : MemLp (fun p : (A → ℝ) × (A → ℝ) => √(∑ a, p.2 a ^ 2)) 2 (Q1.prod Q2) := by
    refine (memLp_two_iff_integrable_sq mD.aestronglyMeasurable).2 (iD.congr (.of_forall fun p => ?_))
    exact (Real.sq_sqrt (sum_nonneg fun a _ => sq_nonneg _)).symm
  have cs := integral_mul_le_Lp_mul_Lq_of_nonneg (μ := Q1.prod Q2) Real.HolderConjugate.two_two
    (.of_forall fun p => Real.sqrt_nonneg (∑ a, (p.1 + p.2) a ^ 2)) (.of_forall fun p => Real.sqrt_nonneg (∑ a, p.2 a ^ 2))
    (by simpa using lT) (by simpa using lD)
  simp only [Real.rpow_two, Real.sq_sqrt (sum_nonneg fun a _ => sq_nonneg _), ← Real.sqrt_eq_rpow] at cs
  have msq : Measurable fun θ : A → ℝ => ∑ a, θ a ^ 2 :=
    Finset.measurable_sum _ fun a _ => (measurable_pi_apply a).pow_const 2
  have eT : ∫ θ, ∑ a, θ a ^ 2 ∂(Q1.prod Q2).map (fun p => p.1 + p.2) = ∫ p, ∑ a, (p.1 + p.2) a ^ 2 ∂Q1.prod Q2 :=
    integral_map hadd.aemeasurable msq.aestronglyMeasurable
  have eD : ∫ δ, ∑ a, δ a ^ 2 ∂Q2 = ∫ p, ∑ a, p.2 a ^ 2 ∂Q1.prod Q2 := by
    have h := integral_map (μ := Q1.prod Q2) measurable_snd.aemeasurable msq.aestronglyMeasurable
    rwa [(measurePreserving_snd (μ := Q1) (ν := Q2)).map_eq] at h
  rw [v1, v2, hR, integral_prod _ iF, integral_prod _ iF', ← integral_sub iF.integral_prod_left iF'.integral_prod_left, eT, eD]
  refine (abs_integral_le_integral_abs).trans ?_
  refine (integral_mono_of_nonneg (.of_forall fun _ => abs_nonneg _) ((lT.integrable_mul lD).const_mul _)
    (.of_forall fun p => earned_shift hσ H hπ p.1 p.2)).trans ?_
  rw [integral_const_mul]
  gcongr
  exact cs

/-- **Loss of planning on what the memory kept.** `π'` is within `η` of the best on the kept belief. -/
theorem loss_drop (Q1 Q2 : Measure (A → ℝ)) [IsProbabilityMeasure Q1] [IsProbabilityMeasure Q2] {σ : ℝ≥0} (hσ : σ ≠ 0)
    (H : ℕ) {π π' : Policy A} (hπ : Meas π) (hπ' : Meas π') (h1 : ∀ a, MemLp (fun θ : A → ℝ => θ a) 2 Q1)
    (h2 : ∀ a, MemLp (fun θ : A → ℝ => θ a) 2 Q2) (h0 : ∀ a, ∫ θ, θ a ∂Q2 = 0) {η : ℝ}
    (hopt : value Q1 σ H π ≤ value Q1 σ H π' + η) :
    value ((Q1.prod Q2).map fun p => p.1 + p.2) σ H π ≤ value ((Q1.prod Q2).map fun p => p.1 + p.2) σ H π' + η +
      2 * (H * √(2 * H / (Real.pi * σ)) * (√(∫ θ, ∑ a, θ a ^ 2 ∂(Q1.prod Q2).map fun p => p.1 + p.2) *
        √(∫ δ, ∑ a, δ a ^ 2 ∂Q2))) := by
  have a := abs_le.1 (value_drop Q1 Q2 hσ H hπ h1 h2 h0)
  have b := abs_le.1 (value_drop Q1 Q2 hσ H hπ' h1 h2 h0)
  linarith [a.2, b.1]

end Drop

/-! ### In the linear-Gaussian model -/

section Lin
variable {A ι : Type*} [Fintype A] [Fintype ι] [DecidableEq ι]

omit [Fintype A] [DecidableEq ι] in
lemma measurable_lin (x : A → ι → ℝ) : Measurable fun (w : EuclideanSpace ℝ ι) a => x a ⬝ᵥ w.ofLp := by
  refine Measurable.of_eval fun a => ?_
  simp only [dotProduct]; fun_prop

instance (x : A → ι → ℝ) (μ : ι → ℝ) (P : Matrix ι ι ℝ) : IsProbabilityMeasure (linBelief x μ P) :=
  (Measure.isProbabilityMeasure_map_iff (measurable_lin x).aemeasurable).2 inferInstance

lemma linBelief_proj (x : A → ι → ℝ) (μ : ι → ℝ) {P : Matrix ι ι ℝ} (hP : P.PosSemidef) (t : A → ℝ) :
    (linBelief x μ P).map (fun w => t ⬝ᵥ w) =
      gaussianReal (∑ a, t a * (x a ⬝ᵥ μ)) (∑ a, ∑ b, t a * t b * (x a ⬝ᵥ P *ᵥ x b)).toNNReal := by
  set y : ι → ℝ := ∑ a, t a • x a with hy
  have h := (measurePreserving_inner_multivariateGaussian (μ := WithLp.toLp 2 μ) hP (WithLp.toLp 2 y)).map_eq
  have e : (fun w : A → ℝ => t ⬝ᵥ w) ∘ (fun (w : EuclideanSpace ℝ ι) a => x a ⬝ᵥ w.ofLp) =
      fun w => ⟪WithLp.toLp 2 y, w⟫ := by
    funext w
    rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [Function.comp, star_trivial, hy, dotProduct_sum, dotProduct_smul, smul_eq_mul]
    simp only [dotProduct]
    exact sum_congr rfl fun a _ => by congr 1; exact sum_congr rfl fun i _ => mul_comm _ _
  unfold linBelief
  rw [Measure.map_map (by simp only [dotProduct]; fun_prop) (measurable_lin x), e, h]
  congr 1
  · rw [EuclideanSpace.inner_eq_star_dotProduct]
    simp only [star_trivial, hy, dotProduct_sum, dotProduct_smul, smul_eq_mul]
    exact sum_congr rfl fun a _ => by rw [dotProduct_comm]
  · congr 1
    simp only [hy, mulVec_sum, mulVec_smul, sum_dotProduct, dotProduct_sum, smul_dotProduct, dotProduct_smul, smul_eq_mul]
    simp only [mul_sum]; rw [sum_comm]
    exact sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring

/-- **Exact sufficiency.** For policies confined to the behaviours in `A`, only `S` and `P` read through the features
`A` uses matter: if two memories agree on `x a · S` and `x a · P x b`, every such policy has the same value. -/
theorem used_directions_suffice (x : A → ι → ℝ) {μ μ' : ι → ℝ} {P P' : Matrix ι ι ℝ} (hP : P.PosSemidef)
    (hP' : P'.PosSemidef) (hμ : ∀ a, x a ⬝ᵥ μ = x a ⬝ᵥ μ') (hPP : ∀ a b, x a ⬝ᵥ P *ᵥ x b = x a ⬝ᵥ P' *ᵥ x b) :
    linBelief x μ P = linBelief x μ' P' ∧ ∀ σ H π, value (linBelief x μ P) σ H π = value (linBelief x μ' P') σ H π := by
  have : linBelief x μ P = linBelief x μ' P' := cramer_wold fun t => by
    rw [linBelief_proj x μ hP, linBelief_proj x μ' hP']; simp only [hμ, hPP]
  exact ⟨this, fun σ H π => by rw [this]⟩

lemma linBelief_add (x : A → ι → ℝ) (μ : ι → ℝ) {P R : Matrix ι ι ℝ} (hP : P.PosSemidef) (hR : R.PosSemidef) :
    ((linBelief x μ P).prod (linBelief x 0 R)).map (fun p => p.1 + p.2) = linBelief x μ (P + R) := by
  have hadd : Measurable fun p : (A → ℝ) × (A → ℝ) => p.1 + p.2 := measurable_fst.add measurable_snd
  have hp := (Measure.isProbabilityMeasure_map_iff (μ := (linBelief x μ P).prod (linBelief x 0 R)) hadd.aemeasurable).2
    inferInstance
  refine cramer_wold fun t => ?_
  have hdot : Measurable fun w : A → ℝ => t ⬝ᵥ w := by simp only [dotProduct]; fun_prop
  rw [Measure.map_map hdot hadd, linBelief_proj x μ (hP.add hR)]
  have l1 : HasLaw (fun p : (A → ℝ) × (A → ℝ) => t ⬝ᵥ p.1) _ ((linBelief x μ P).prod (linBelief x 0 R)) :=
    ⟨(hdot.comp measurable_fst).aemeasurable, by
      rw [show (fun p : (A → ℝ) × (A → ℝ) => t ⬝ᵥ p.1) = (fun w => t ⬝ᵥ w) ∘ Prod.fst from rfl,
        ← Measure.map_map hdot measurable_fst, measurePreserving_fst.map_eq, linBelief_proj x μ hP]⟩
  have l2 : HasLaw (fun p : (A → ℝ) × (A → ℝ) => t ⬝ᵥ p.2) _ ((linBelief x μ P).prod (linBelief x 0 R)) :=
    ⟨(hdot.comp measurable_snd).aemeasurable, by
      rw [show (fun p : (A → ℝ) × (A → ℝ) => t ⬝ᵥ p.2) = (fun w => t ⬝ᵥ w) ∘ Prod.snd from rfl,
        ← Measure.map_map hdot measurable_snd, measurePreserving_snd.map_eq, linBelief_proj x 0 hR]⟩
  have ind := indepFun_prod (μ := linBelief x μ P) (ν := linBelief x 0 R) hdot hdot
  have h := gaussianReal_add_gaussianReal_of_indepFun ind l1 l2
  have e : (fun w => t ⬝ᵥ w) ∘ (fun p : (A → ℝ) × (A → ℝ) => p.1 + p.2) =
      (fun p => t ⬝ᵥ p.1) + fun p => t ⬝ᵥ p.2 := by funext p; simp [dotProduct_add]
  have nonneg : ∀ {P : Matrix ι ι ℝ}, P.PosSemidef → 0 ≤ ∑ a, ∑ b, t a * t b * (x a ⬝ᵥ P *ᵥ x b) := by
    intro P hP
    have h := hP.dotProduct_mulVec_nonneg (∑ a, t a • x a)
    simp only [star_trivial, mulVec_sum, mulVec_smul, sum_dotProduct, dotProduct_sum, smul_dotProduct, dotProduct_smul,
      smul_eq_mul] at h
    simp only [mul_sum] at h; rw [sum_comm] at h
    exact h.trans (le_of_eq (sum_congr rfl fun a _ => sum_congr rfl fun b _ => by ring))
  rw [e, h]
  congr 1
  · simp
  · rw [← Real.toNNReal_add (nonneg hP) (nonneg hR)]
    congr 1
    simp only [add_mulVec, dotProduct_add, mul_add, sum_add_distrib]

/-- Total prior size and total dropped size, read through the features in use. -/
noncomputable def energy (x : A → ι → ℝ) (μ : ι → ℝ) (P : Matrix ι ι ℝ) : ℝ := ∑ a, ((x a ⬝ᵥ μ) ^ 2 + x a ⬝ᵥ P *ᵥ x a)

lemma linBelief_coord [DecidableEq A] (x : A → ι → ℝ) (μ : ι → ℝ) {P : Matrix ι ι ℝ} (hP : P.PosSemidef) (a : A) :
    HasLaw (fun θ : A → ℝ => θ a) (gaussianReal (x a ⬝ᵥ μ) (x a ⬝ᵥ P *ᵥ x a).toNNReal) (linBelief x μ P) := by
  refine ⟨(measurable_pi_apply a).aemeasurable, ?_⟩
  have h := linBelief_proj x μ hP (Pi.single a 1)
  simpa [Pi.single_apply, ite_mul, mul_ite] using h

lemma second_moment {μ : ℝ} {v : ℝ≥0} : ∫ x, x ^ 2 ∂gaussianReal μ v = μ ^ 2 + v := by
  have hm : MemLp (fun x : ℝ => x) 2 (gaussianReal μ v) := memLp_id_gaussianReal (μ := μ) (v := v) 2
  have h := variance_fun_id_gaussianReal (μ := μ) (v := v)
  rw [variance_eq_sub hm] at h
  have e : ∫ x, x ∂gaussianReal μ v = μ := integral_id_gaussianReal
  rw [e] at h
  have : ∫ x, x ^ 2 ∂gaussianReal μ v = ∫ x, ((fun x : ℝ => x) ^ 2) x ∂gaussianReal μ v := rfl
  linarith

lemma linBelief_energy (x : A → ι → ℝ) (μ : ι → ℝ) {P : Matrix ι ι ℝ} (hP : P.PosSemidef) :
    (∀ a, MemLp (fun θ : A → ℝ => θ a) 2 (linBelief x μ P)) ∧ ∫ θ, ∑ a, θ a ^ 2 ∂linBelief x μ P = energy x μ P := by
  classical
  have hl := linBelief_coord x μ hP
  have mem : ∀ a, MemLp (fun θ : A → ℝ => θ a) 2 (linBelief x μ P) := fun a => by
    have := (memLp_id_gaussianReal (μ := x a ⬝ᵥ μ) (v := (x a ⬝ᵥ P *ᵥ x a).toNNReal) 2)
    exact this.comp_measurePreserving ⟨measurable_pi_apply a, (hl a).map_eq⟩
  refine ⟨mem, ?_⟩
  rw [integral_finsetSum _ fun a _ => (mem a).integrable_sq]
  refine sum_congr rfl fun a _ => ?_
  have : ∫ θ, θ a ^ 2 ∂linBelief x μ P = ∫ y, y ^ 2 ∂gaussianReal (x a ⬝ᵥ μ) (x a ⬝ᵥ P *ᵥ x a).toNNReal := by
    rw [← (hl a).map_eq, integral_map (hl a).aemeasurable (f := fun y : ℝ => y ^ 2) (by fun_prop)]
  rw [this, second_moment, Real.coe_toNNReal _ (by simpa using hP.dotProduct_mulVec_nonneg (x a))]

/-- **How much of `P` may be dropped.** The true coverage is `P + R` and the memory keeps `S` and `P` (any positive
semidefinite remainder `R`: spectral truncation, projection onto some behaviours, ...). `A` is the set of behaviours in
use. With `ρ = Σ_a x_a·R x_a` (dropped variance along behaviours in use) and `E = Σ_a (x_a·S)² + x_a·(P+R)x_a`, planning on
the kept memory loses at most `2 H sqrt(2 H ρ E / (π σ))`: per step, `sqrt(E)` times `1.6 sqrt(H ρ / σ)`. -/
theorem truncation_loss [MeasurableSpace A] [DiscreteMeasurableSpace A] (x : A → ι → ℝ) (S : ι → ℝ) {P R : Matrix ι ι ℝ}
    (hP : P.PosSemidef) (hR : R.PosSemidef) {σ : ℝ≥0} (hσ : σ ≠ 0) (H : ℕ) {π π' : Policy A} (hπ : Meas π) (hπ' : Meas π')
    {η : ℝ} (hopt : value (linBelief x S P) σ H π ≤ value (linBelief x S P) σ H π' + η) :
    value (linBelief x S (P + R)) σ H π ≤ value (linBelief x S (P + R)) σ H π' + η +
      2 * (H * √(2 * H / (Real.pi * σ)) * (√(energy x S (P + R)) * √(∑ a, x a ⬝ᵥ R *ᵥ x a))) := by
  classical
  obtain ⟨m1, _⟩ := linBelief_energy x S hP
  obtain ⟨m2, e2⟩ := linBelief_energy x 0 hR
  have h0 : ∀ a, ∫ θ, θ a ∂linBelief x 0 R = 0 := fun a => by
    have h := linBelief_coord x 0 hR a
    calc ∫ θ, θ a ∂linBelief x 0 R = ∫ y, y ∂((linBelief x 0 R).map fun θ => θ a) :=
          (integral_map h.aemeasurable (f := fun y : ℝ => y) (by fun_prop)).symm
      _ = 0 := by rw [h.map_eq]; simp
  have h := loss_drop (linBelief x S P) (linBelief x 0 R) hσ H hπ hπ' m1 m2 h0 hopt
  rw [linBelief_add x S hP hR, (linBelief_energy x S (hP.add hR)).2, e2] at h
  simpa [energy] using h

end Lin
end Necessity

#print axioms Necessity.used_directions_suffice
#print axioms Necessity.value_drop
#print axioms Necessity.truncation_loss
