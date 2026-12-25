import Coverage

/-! # Coverage only along plausibly good behaviours is not enough

Phase 1: optionally practise a probe `q` once. Phase 2: commit for `H` steps to `+` or `-`, which pay `±w1`.
`q` pays `M w1 + B w2 - C` and its outcome is seen with noise. `C` grows with `H`, so `q` is never worth doing for its own
pay. Coverage along the two good behaviours is `Var w1 = v` in both histories. They differ only in `Var w2 = V`, a
direction that only the bad behaviour `q` uses. -/

open MeasureTheory ProbabilityTheory Finset Matrix
open scoped NNReal ENNReal

namespace Necessity

/-- Best use of a Gaussian signal for a bounded decision. -/
lemma signal_value {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {X S : Ω → ℝ}
    (hG : HasGaussianLaw (fun ω => (X ω, S ω)) P) (hmX : Measurable X) (hmS : Measurable S)
    (hX : ∫ ω, X ω ∂P = 0) (hS : ∫ ω, S ω ∂P = 0) (hv : Var[S; P] ≠ 0) {f : ℝ → ℝ} (hf : Measurable f)
    (hf1 : ∀ y, |f y| ≤ 1) :
    ∫ ω, X ω * f (S ω) ∂P ≤ 2 * (|cov[X, S; P]| / √(2 * Real.pi * Var[S; P])) := by
  set V := Var[S; P] with hV
  have hV0 : 0 < V := lt_of_le_of_ne (variance_nonneg _ _) (Ne.symm hv)
  set κ := cov[X, S; P] / V with hκ
  have gX : HasGaussianLaw X P := hG.fst
  have gS : HasGaussianLaw S P := hG.snd
  have iX := gX.integrable
  have iS := gS.integrable
  let U : Ω → ℝ := fun ω => X ω - κ * S ω
  have hU0 : ∫ ω, U ω ∂P = 0 := by
    simp only [U]; rw [integral_sub iX (iS.const_mul _), integral_const_mul, hX, hS]; simp
  have hUS : HasGaussianLaw (fun ω => (U ω, S ω)) P := by
    have := hG.map_fun ((ContinuousLinearMap.fst ℝ ℝ ℝ - κ • ContinuousLinearMap.snd ℝ ℝ ℝ).prod
      (ContinuousLinearMap.snd ℝ ℝ ℝ))
    simpa [U] using this
  have hcov : cov[U, S; P] = 0 := by
    have : cov[U, S; P] = cov[X, S; P] - κ * cov[S, S; P] := by
      simp only [U]
      rw [covariance_fun_sub_left gX.memLp_two (gS.memLp_two.const_mul _) gS.memLp_two, covariance_const_mul_left]
    rw [this, covariance_self hmS.aemeasurable, hκ, ← hV]; field_simp; ring
  have hind : IndepFun U (fun ω => f (S ω)) P :=
    (hUS.indepFun_of_covariance_eq_zero hcov).comp measurable_id hf
  have hmU : Measurable U := hmX.sub (hmS.const_mul _)
  have bdd : ∀ {Z : Ω → ℝ}, Integrable Z P → Integrable (fun ω => Z ω * f (S ω)) P := fun hZ =>
    hZ.mul_bdd (c := 1) (hf.comp hmS).aestronglyMeasurable (.of_forall fun ω => by simpa using hf1 (S ω))
  have split : ∀ ω, X ω * f (S ω) = κ * (S ω * f (S ω)) + U ω * f (S ω) := fun ω => by simp only [U]; ring
  simp_rw [split]
  have iU : Integrable U P := iX.sub (iS.const_mul κ)
  rw [integral_add ((bdd iS).const_mul _) (bdd iU), integral_const_mul,
    hind.integral_fun_mul_eq_mul_integral hmU.aestronglyMeasurable (hf.comp hmS).aestronglyMeasurable, hU0, zero_mul,
    add_zero]
  have hlaw : P.map S = gaussianReal 0 V.toNNReal := by rw [gS.map_eq_gaussianReal, hS]
  have habs : ∫ ω, |S ω| ∂P = 2 * √(V / (2 * Real.pi)) := by
    have : ∫ ω, |S ω| ∂P = ∫ x, |x| ∂(P.map S) := (integral_map hmS.aemeasurable (f := fun x : ℝ => |x|) (by fun_prop)).symm
    rw [this, hlaw, integral_abs_gauss, Real.coe_toNNReal _ hV0.le]
  have h1 : |∫ ω, S ω * f (S ω) ∂P| ≤ 2 * √(V / (2 * Real.pi)) := by
    rw [← habs]
    refine abs_integral_le_integral_abs.trans (integral_mono (bdd iS).abs iS.abs fun ω => ?_)
    show |S ω * f (S ω)| ≤ |S ω|
    rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (hf1 _)
  calc κ * ∫ ω, S ω * f (S ω) ∂P ≤ |κ| * (2 * √(V / (2 * Real.pi))) := by
        refine (le_abs_self _).trans ?_
        rw [abs_mul]; gcongr
    _ = _ := by
        rw [hκ, abs_div, abs_of_pos hV0, Real.sqrt_div hV0.le, Real.sqrt_mul (by positivity) V]
        have h1 : √V * √V = V := Real.mul_self_sqrt hV0.le
        have h2 : √V ≠ 0 := by positivity
        have h3 : √(2 * Real.pi) ≠ 0 := by positivity
        field_simp
        rw [Real.sq_sqrt hV0.le]

section White
variable {I : Type*} [Fintype I]

lemma white_pair (t u : I → ℝ) :
    HasGaussianLaw (fun w : I → ℝ => (t ⬝ᵥ w, u ⬝ᵥ w)) (white I 1) ∧ cov[fun w => t ⬝ᵥ w, fun w => u ⬝ᵥ w; white I 1] = t ⬝ᵥ u ∧
      Var[fun w : I → ℝ => u ⬝ᵥ w; white I 1] = u ⬝ᵥ u ∧ ∫ w, u ⬝ᵥ w ∂white I 1 = 0 := by
  have mp : ∀ i, MeasurePreserving (fun w : I → ℝ => w i) (white I 1) (gaussianReal 0 1) := fun i =>
    measurePreserving_eval (fun _ : I => gaussianReal 0 1) i
  have hi : iIndepFun (fun (i : I) (w : I → ℝ) => w i) (white I 1) :=
    iIndepFun_pi (μ := fun _ : I => gaussianReal 0 1) (X := fun _ (x : ℝ) => x) fun i => aemeasurable_id
  have hg : HasGaussianLaw (fun w (i : I) => (w i : ℝ)) (white I 1) :=
    hi.hasGaussianLaw fun i => HasLaw.hasGaussianLaw (μ := gaussianReal 0 1) (mp i).hasLaw
  have g : HasGaussianLaw (fun w : I → ℝ => (t ⬝ᵥ w, u ⬝ᵥ w)) (white I 1) := by
    have := hg.map_fun ((∑ i, t i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : I => ℝ) i).prod
      (∑ i, u i • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : I => ℝ) i))
    convert this using 2 with w
    simp [dotProduct, _root_.sum_apply]
  have nn : ∀ t : I → ℝ, 0 ≤ t ⬝ᵥ t := fun t => by simpa using dotProduct_star_self_nonneg t
  have hm : ∀ t : I → ℝ, Measurable fun w : I → ℝ => t ⬝ᵥ w := fun t => by simp only [dotProduct]; fun_prop
  have hvar : ∀ t : I → ℝ, Var[fun w : I → ℝ => t ⬝ᵥ w; white I 1] = t ⬝ᵥ t := fun t => by
    have hp : MeasurePreserving (fun w : I → ℝ => t ⬝ᵥ w) (white I 1) _ := ⟨hm t, white_proj 1 t⟩
    have h := hp.variance_fun_comp (f := fun x : ℝ => x) (by fun_prop)
    rw [variance_fun_id_gaussianReal] at h
    simpa [Real.coe_toNNReal _ (nn t)] using h
  have hmean : ∫ w, u ⬝ᵥ w ∂white I 1 = 0 := by
    calc ∫ w, u ⬝ᵥ w ∂white I 1 = ∫ x, x ∂((white I 1).map fun w => u ⬝ᵥ w) :=
          (integral_map (hm u).aemeasurable (f := fun x : ℝ => x) (by fun_prop)).symm
      _ = 0 := by rw [white_proj]; simp
  refine ⟨g, ?_, hvar u, hmean⟩
  have h := variance_fun_add g.fst.memLp_two g.snd.memLp_two
  have e : (fun w : I → ℝ => t ⬝ᵥ w + u ⬝ᵥ w) = fun w => (t + u) ⬝ᵥ w := by funext w; rw [add_dotProduct]
  rw [e, hvar, hvar, hvar] at h
  simp only [add_dotProduct, dotProduct_add] at h
  rw [dotProduct_comm u t] at h
  linarith

end White

/-- `z` standard normal in ℝ³: `w1 = √v z0`, `w2 = √V z1`, observation noise `√σ z2`. Return of probing once and then
following the commitment rule `f` (`f y = 1`: always `+`, `-1`: always `-`, between: a mixture) for `H` steps. -/
noncomputable def probeReturn (v V σ M B C : ℝ) (H : ℕ) (f : ℝ → ℝ) : ℝ :=
  ∫ z, ((M * (√v * z 0) + B * (√V * z 1) - C) +
    H * ((√v * z 0) * f (M * (√v * z 0) + B * (√V * z 1) - C + √σ * z 2))) ∂white (Fin 3) 1

theorem probeReturn_le {v V σ : ℝ} (hv : 0 < v) (hV : 0 ≤ V) (hσ : 0 < σ) {M : ℝ} (hM : 0 < M) (B C : ℝ) (H : ℕ) {f : ℝ → ℝ}
    (hf : Measurable f) (hf1 : ∀ y, |f y| ≤ 1) :
    probeReturn v V σ M B C H f ≤ -C + H * (2 * (M * v / √(2 * Real.pi * (M ^ 2 * v + B ^ 2 * V + σ)))) ∧
    probeReturn v V σ M B C H (fun y => if 0 < y + C then 1 else -1) =
      -C + H * (2 * (M * v / √(2 * Real.pi * (M ^ 2 * v + B ^ 2 * V + σ)))) := by
  let t : Fin 3 → ℝ := ![√v, 0, 0]
  let u : Fin 3 → ℝ := ![M * √v, B * √V, √σ]
  let r : Fin 3 → ℝ := ![M * √v, B * √V, 0]
  have hsv : √v * √v = v := Real.mul_self_sqrt hv.le
  have hsV : √V * √V = V := Real.mul_self_sqrt hV
  have hsσ : √σ * √σ = σ := Real.mul_self_sqrt hσ.le
  obtain ⟨g, hc, hvar, hu0⟩ := white_pair t u
  obtain ⟨gr, _, _, ht0⟩ := white_pair r t
  obtain ⟨_, _, _, hr0⟩ := white_pair t r
  have et : ∀ z : Fin 3 → ℝ, t ⬝ᵥ z = √v * z 0 := fun z => by simp [t, dotProduct, Fin.sum_univ_three]
  have eu : ∀ z : Fin 3 → ℝ, u ⬝ᵥ z = M * (√v * z 0) + B * (√V * z 1) + √σ * z 2 := fun z => by
    simp [u, dotProduct, Fin.sum_univ_three]; ring
  have er : ∀ z : Fin 3 → ℝ, r ⬝ᵥ z = M * (√v * z 0) + B * (√V * z 1) := fun z => by
    simp [r, dotProduct, Fin.sum_univ_three]; ring
  have hc' : t ⬝ᵥ u = M * v := by
    simp only [t, u, dotProduct, Fin.sum_univ_three]; simp; linear_combination M * hsv
  have hvar' : u ⬝ᵥ u = M ^ 2 * v + B ^ 2 * V + σ := by
    simp only [u, dotProduct, Fin.sum_univ_three]; simp
    linear_combination M ^ 2 * hsv + B ^ 2 * hsV + hsσ
  have hm : ∀ t : Fin 3 → ℝ, Measurable fun w : Fin 3 → ℝ => t ⬝ᵥ w := fun t => by simp only [dotProduct]; fun_prop
  have hvpos : 0 < M ^ 2 * v + B ^ 2 * V + σ := by positivity
  have expand : ∀ f : ℝ → ℝ, Measurable f → (∀ y, |f y| ≤ 1) → probeReturn v V σ M B C H f =
      -C + H * ∫ z, (t ⬝ᵥ z) * f (u ⬝ᵥ z - C) ∂white (Fin 3) 1 := by
    intro f hf hf1
    have e : ∀ z : Fin 3 → ℝ, (M * (√v * z 0) + B * (√V * z 1) - C) +
        H * ((√v * z 0) * f (M * (√v * z 0) + B * (√V * z 1) - C + √σ * z 2)) =
        (r ⬝ᵥ z - C) + H * ((t ⬝ᵥ z) * f (u ⬝ᵥ z - C)) := fun z => by
      rw [et, eu, er]; congr 4; ring
    unfold probeReturn
    simp_rw [e]
    have ir : Integrable (fun z => r ⬝ᵥ z) (white (Fin 3) 1) := gr.fst.integrable
    have it : Integrable (fun z => t ⬝ᵥ z) (white (Fin 3) 1) := g.fst.integrable
    have itf : Integrable (fun z => (t ⬝ᵥ z) * f (u ⬝ᵥ z - C)) (white (Fin 3) 1) :=
      it.mul_bdd (c := 1) (hf.comp ((hm u).sub_const C)).aestronglyMeasurable (.of_forall fun z => by simpa using hf1 _)
    have irC : Integrable (fun z => r ⬝ᵥ z - C) (white (Fin 3) 1) := ir.sub (integrable_const C)
    rw [integral_add irC (itf.const_mul _), integral_sub ir (integrable_const C), hr0,
      integral_const_mul]
    simp
  constructor
  · rw [expand f hf hf1]
    have h := signal_value g (hm t) (hm u) ht0 hu0 (by rw [hvar, hvar']; exact hvpos.ne') (f := fun y => f (y - C))
      (hf.comp (measurable_id.sub_const C)) fun y => hf1 _
    rw [hc, hvar, hc', hvar', abs_of_pos (by positivity)] at h
    gcongr
  · rw [expand _ (Measurable.ite (measurableSet_lt measurable_const (by fun_prop)) measurable_const measurable_const)
      fun y => by split_ifs <;> simp]
    have h := integral_mul_pos g (hm t) (hm u) ht0 hu0 (by rw [hvar, hvar']; exact hvpos.ne')
    rw [hc, hvar, hc', hvar'] at h
    have it : Integrable (fun z => t ⬝ᵥ z) (white (Fin 3) 1) := g.fst.integrable
    have ip : Integrable (fun z => if 0 < u ⬝ᵥ z then t ⬝ᵥ z else 0) (white (Fin 3) 1) :=
      Integrable.mono' it.abs (Measurable.ite (measurableSet_lt measurable_const (hm u)) (hm t)
        measurable_const).aestronglyMeasurable (.of_forall fun z => by split_ifs <;> simp)
    have e : ∀ z : Fin 3 → ℝ, (t ⬝ᵥ z) * (if 0 < u ⬝ᵥ z - C + C then (1 : ℝ) else -1) =
        2 * (if 0 < u ⬝ᵥ z then t ⬝ᵥ z else 0) - t ⬝ᵥ z := fun z => by
      rw [sub_add_cancel]; split_ifs <;> ring
    simp_rw [e]
    rw [integral_sub (ip.const_mul _) it, integral_const_mul, h, ht0, sub_zero]

/-- **A linear loss from ignoring coverage of a behaviour that is never good.** Take `M² v = σ`, `B² V = 198 σ` in the
second history and `V = 0` in the first. Same `S`, same coverage of every plausibly good behaviour. Without probing the
return is `0` whatever is committed to. For every probability `p` of probing (forced to be the same in both, since the memory
is), and even with the ideal use of the outcome afterwards, one of the two losses is at least `H sqrt(v) / 10`. -/
theorem plausible_only_fails {v V σ M B : ℝ} (hv : 0 < v) (hV : 0 ≤ V) (hσ : 0 < σ) (hM : 0 < M) (hMv : M ^ 2 * v = σ)
    (hBV : B ^ 2 * V = 198 * σ) (H : ℕ) :
    ∃ C : ℝ, H * √v / 4 ≤ C ∧ ∀ p ∈ Set.Icc (0 : ℝ) 1, ∀ f f' : ℝ → ℝ, Measurable f → Measurable f' → (∀ y, |f y| ≤ 1) →
      (∀ y, |f' y| ≤ 1) → ∃ best : ℝ → ℝ,
        H * √v / 10 ≤ probeReturn v 0 σ M B C H best - p * probeReturn v 0 σ M B C H f ∨
        H * √v / 10 ≤ 0 - p * probeReturn v V σ M B C H f' := by
  set g := √(v / Real.pi) with hg
  have hπ := Real.pi_pos
  have gain : ∀ k : ℝ, 0 < k → 2 * (M * v / √(2 * Real.pi * (k ^ 2 * (2 * σ)))) = g / k := by
    intro k hk
    rw [hg, eq_div_iff hk.ne']
    symm
    rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
    have : √(2 * Real.pi * (k ^ 2 * (2 * σ))) * √(2 * Real.pi * (k ^ 2 * (2 * σ))) = 2 * Real.pi * (k ^ 2 * (2 * σ)) :=
      Real.mul_self_sqrt (by positivity)
    have h0 : √(2 * Real.pi * (k ^ 2 * (2 * σ))) ≠ 0 := by positivity
    generalize √(2 * Real.pi * (k ^ 2 * (2 * σ))) = s at this h0 ⊢
    symm
    calc _ = 4 * k ^ 2 * (M ^ 2 * v) * v / (s * s) := by field_simp; ring
      _ = _ := by rw [this, hMv]; field_simp; norm_num
  have g1 : 2 * (M * v / √(2 * Real.pi * (M ^ 2 * v + B ^ 2 * 0 + σ))) = g := by
    have := gain 1 one_pos
    rw [div_one] at this
    rw [← this, hMv]; congr 4; ring
  have g2 : 2 * (M * v / √(2 * Real.pi * (M ^ 2 * v + B ^ 2 * V + σ))) = g / 10 := by
    rw [← gain 10 (by norm_num), hMv, hBV]; congr 4; ring
  have hgv : 56 / 100 * √v ≤ g := by
    refine Real.le_sqrt_of_sq_le ?_
    rw [mul_pow, Real.sq_sqrt hv.le, le_div_iff₀ hπ]
    have := Real.pi_lt_d2
    nlinarith
  have hsv : 0 < √v := Real.sqrt_pos.2 hv
  have hH : (0 : ℝ) ≤ H := Nat.cast_nonneg H
  refine ⟨55 / 100 * (H * g), by nlinarith [mul_le_mul_of_nonneg_left hgv hH], ?_⟩
  rintro p ⟨hp0, hp1⟩ f f' hf hf' h1 h1'
  refine ⟨fun y => if 0 < y + 55 / 100 * (H * g) then 1 else -1, ?_⟩
  have a := (probeReturn_le hv le_rfl hσ hM B (55 / 100 * (H * g)) H hf h1)
  have b := (probeReturn_le hv hV hσ hM B (55 / 100 * (H * g)) H hf' h1').1
  rw [g1] at a; rw [g2] at b
  rw [a.2]
  have a1 := mul_le_mul_of_nonneg_left a.1 hp0
  have b1 := mul_le_mul_of_nonneg_left b hp0
  have hHg := mul_le_mul_of_nonneg_left hgv hH
  have hHv : 0 ≤ H * √v := by positivity
  by_cases hp : p ≤ 1 / 2
  · left; nlinarith [mul_nonneg (sub_nonneg.2 hp) (mul_nonneg hH (Real.sqrt_nonneg (v / Real.pi)))]
  · right; nlinarith [mul_nonneg (sub_nonneg.2 (not_le.1 hp).le) (mul_nonneg hH (Real.sqrt_nonneg (v / Real.pi)))]

end Necessity

#print axioms Necessity.probeReturn_le
#print axioms Necessity.plausible_only_fails
