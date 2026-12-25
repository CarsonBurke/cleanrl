import BamdpFixedPrior

/-!
# Every policy loses the square root of `N` for some prior

Behaviours are the corners of a cube: pay is `∑ i, ± w i`, one sign per hidden weight. The prior is centred with variance `v / (π N)` in
every direction, chosen after `N`. Then every policy, the Bayes optimum included, earns at least `d √(N v) / (√2 π)` less in `N` episodes
than full knowledge of the weights (`every_policy_loses`). `d = 1` is the case of two behaviours. There are `2 ^ d` behaviours, so the
bounds of `BamdpRate` and `BamdpSharp`, of order `√(N v d log |A|)` up to a logarithm of `N`, have the right order
as bounds on the loss against full knowledge. This says nothing about the loss against the Bayes optimum.

The proof follows the squared length of the predicted weights: one episode adds at most `s ^ 2 d / v` to its mean, and pay is at most
`d τ / 2` plus that length over `2 τ`.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

lemma abs_mean {s : ℝ} (hs : 0 < s) : ∫ u, |u| ∂gaussianReal 0 s.toNNReal = √(2 * s / Real.pi) := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have hpi := Real.pi_pos
  rw [integral_gaussianReal_eq_integral_smul hV0]
  have e : ∀ u : ℝ, gaussianPDFReal 0 s.toNNReal u • |u| =
      (fun r : ℝ => (√(2 * Real.pi * s))⁻¹ * (r * Real.exp (-(2 * s)⁻¹ * r ^ 2))) |u| := fun u => by
    simp only [gaussianPDFReal_def, Real.coe_toNNReal s hs.le, smul_eq_mul, sub_zero, sq_abs]
    rw [show -(2 * s)⁻¹ * u ^ 2 = -u ^ 2 / (2 * s) by field_simp]; ring
  have h0 : ∫ r in Set.Ioi (0 : ℝ), r * Real.exp (-(2 * s)⁻¹ * r ^ 2) = s := by
    have h := integral_mul_cexp_neg_mul_sq (b := (((2 * s)⁻¹ : ℝ) : ℂ)) (by rw [Complex.ofReal_re]; positivity)
    have h2 : ∫ r in Set.Ioi (0 : ℝ), ((r * Real.exp (-(2 * s)⁻¹ * r ^ 2) : ℝ) : ℂ) = ((s : ℝ) : ℂ) := by
      have h3 : (2 * (((2 * s)⁻¹ : ℝ) : ℂ))⁻¹ = ((s : ℝ) : ℂ) := by push_cast; field_simp
      rw [← h3, ← h]
      refine integral_congr_ae (Filter.Eventually.of_forall fun r => ?_)
      push_cast; rfl
    rw [integral_complex_ofReal] at h2
    exact_mod_cast h2
  simp_rw [e]
  rw [integral_comp_abs (f := fun r : ℝ => (√(2 * Real.pi * s))⁻¹ * (r * Real.exp (-(2 * s)⁻¹ * r ^ 2))), integral_const_mul, h0]
  symm
  rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
  symm
  have h := Real.sq_sqrt (show 0 ≤ 2 * Real.pi * s by positivity)
  have h' : √(2 * Real.pi * s) ≠ 0 := (Real.sqrt_pos.2 (by positivity)).ne'
  have h2 : (√(2 * Real.pi * s))⁻¹ * (√(2 * Real.pi * s))⁻¹ = (2 * Real.pi * s)⁻¹ := by rw [← mul_inv, ← sq, h]
  calc _ = ((√(2 * Real.pi * s))⁻¹ * (√(2 * Real.pi * s))⁻¹) * (2 * s) ^ 2 := by ring
    _ = _ := by rw [h2]; field_simp

section Cube

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S A : Type*} [MeasurableSpace S]
  [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] {x : A → k → ℝ} {j0 : m} {G : Setup S A k m} {B : ℝ}

/-- A write's direction is short when the coverage matrix is small. -/
lemma write_sq {P : Matrix k k ℝ} (hP : P.PosDef) {s : ℝ} (hs : 0 < s) (hPs : ∀ u, u ⬝ᵥ P *ᵥ u ≤ s * (u ⬝ᵥ u)) (c : k → ℝ) :
    P *ᵥ c ⬝ᵥ P *ᵥ c ≤ s * (c ⬝ᵥ P *ᵥ c) := by
  set u := P *ᵥ c with hu
  have h1 := form_nonneg hP (s • c - u)
  have h2 := hPs u
  have h3 : c ⬝ᵥ P *ᵥ u = u ⬝ᵥ u := by rw [symm_form hP]
  have h4 : u ⬝ᵥ P *ᵥ c = u ⬝ᵥ u := rfl
  have h5 : c ⬝ᵥ P *ᵥ c = c ⬝ᵥ u := rfl
  simp only [mulVec_sub, mulVec_smul, dotProduct_sub, sub_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul, h3, h4] at h1
  rw [h5]
  rw [← hu] at h1
  nlinarith

/-- **What any policy can earn.** Features in the cube, coverage at most `s` in every direction: `n` episodes earn at most this, by the
squared length of the predicted weights. -/
theorem V_le_length (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (h1 : ∀ a i, |x a i| ≤ 1) {s τ : ℝ}
    (hs : 0 < s) (hτ : 0 < τ) :
    ∀ n (z : Mem S k m), (∀ u, u ⬝ᵥ z.2.1.1 *ᵥ u ≤ s * (u ⬝ᵥ u)) → (model G).V (fun y => y j0) 1 n z ≤
      n * (Fintype.card k * τ / 2 + (fun i => z.2.2 i j0) ⬝ᵥ (fun i => z.2.2 i j0) / (2 * τ))
        + s ^ 2 * Fintype.card k / G.v * (n * (n - 1) / 2) / (2 * τ) := by
  have hv := G.v_pos
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  obtain ⟨g, hg⟩ := DensityModel.exists_greedy_Qopt (D := model G) (γ := 1) hr
  have hg' : IsGreedy ((model G).memory.Qstar (fun y => y j0) 1) g := by rwa [DensityModel.Qopt_eq]
  intro n
  induction n with
  | zero => intro z _; simp [DensityModel.V]
  | succ n ih =>
    intro z hz
    refine ciSup_le fun a => ?_
    have hP := z.2.1.2
    set d : ℝ := (Fintype.card k : ℝ) with hd
    set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
    set c := x a with hc
    set w := Belief.gain G.v z.2.1.1 c with hw'
    set σ := Belief.spread G.v z.2.1.1 c with hσ
    have hσ0 : 0 < σ := Belief.spread_pos hv hP
    have mV : Measurable ((model G).V (fun y => y j0) 1 n) := by
      rw [← DensityModel.V_eq]; exact Env.measurable_Vstar hr hg' n
    have bV : ∀ z, |(model G).V (fun y => y j0) 1 n z| ≤ _ := fun z => abs_le_of_env (hw.nonneg n z) (by
      rw [← DensityModel.V_eq]; exact Env.Vstar_le_envelope (hw.envelope hr) hg' n z)
    set c0 := n * (d * τ / 2) + s ^ 2 * d / G.v * (n * (n - 1) / 2) / (2 * τ) with hc0
    set c1 := (n : ℝ) / (2 * τ) with hc1
    let F : ℝ → ℝ := fun u => u + (c0 + c1 * (μ ⬝ᵥ μ)) + (2 * c1 * (μ ⬝ᵥ w)) * (u - c ⬝ᵥ μ) + (c1 * (w ⬝ᵥ w)) * (u - c ⬝ᵥ μ) ^ 2
    set γ := gaussianReal (c ⬝ᵥ μ) σ.toNNReal with hγ
    have iu : Integrable (fun u : ℝ => u) γ := (memLp_id_gaussianReal 1).integrable le_rfl
    have iu1 : Integrable (fun u : ℝ => u - c ⬝ᵥ μ) γ := iu.sub (integrable_const _)
    have iu2 : Integrable (fun u : ℝ => (u - c ⬝ᵥ μ) ^ 2) γ := ((memLp_id_gaussianReal 2).sub (memLp_const (c ⬝ᵥ μ))).integrable_sq
    have eu : ∫ u, u ∂γ = c ⬝ᵥ μ := integral_id_gaussianReal
    have eu1 : ∫ u, (u - c ⬝ᵥ μ) ∂γ = 0 := by rw [integral_sub iu (integrable_const _), eu]; simp
    have eu2 : ∫ u, (u - c ⬝ᵥ μ) ^ 2 ∂γ = σ := by
      have h2 := variance_fun_id_gaussianReal (μ := c ⬝ᵥ μ) (v := σ.toNNReal)
      rw [variance_eq_integral measurable_id'.aemeasurable, integral_id_gaussianReal, Real.coe_toNNReal _ hσ0.le] at h2
      exact h2
    have j1 : Integrable (fun u => u + (c0 + c1 * (μ ⬝ᵥ μ))) γ := iu.add (integrable_const _)
    have j2 : Integrable (fun u => u + (c0 + c1 * (μ ⬝ᵥ μ)) + (2 * c1 * (μ ⬝ᵥ w)) * (u - c ⬝ᵥ μ)) γ := j1.add (iu1.const_mul _)
    have iF : Integrable F γ := j2.add (iu2.const_mul _)
    have eF : ∫ u, F u ∂γ = c ⬝ᵥ μ + (c0 + c1 * (μ ⬝ᵥ μ)) + c1 * (w ⬝ᵥ w) * σ := by
      simp only [F]
      rw [integral_add j2 (iu2.const_mul _), integral_add j1 (iu1.const_mul _), integral_add iu (integrable_const _), integral_const_mul,
        integral_const_mul, eu, eu1, eu2]
      simp
    have hφ : G.φ z.1 a = c := hx _ _
    have hm := pred_marginal (φ := G.φ z.1 a) hv hP z.2.2 j0 (F := F) (by rw [hφ]; exact iF)
    have step : ∀ y, y j0 + (model G).V (fun y => y j0) 1 n ((model G).upd z a y) ≤ F (y j0) := fun y => by
      have h2 := ih ((model G).upd z a y) fun u => (step_form_le hv hP u).trans (hz u)
      have e1 : (fun i => ((model G).upd z a y).2.2 i j0) = μ + (y j0 - c ⬝ᵥ μ) • w := by
        change (fun i => Belief.stepS G.v (G.φ z.1 a) y z.2.1.1 z.2.2 i j0) = _
        rw [hφ, Belief.stepS_col]
      rw [e1] at h2
      simp only [dotProduct_add, add_dotProduct, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm w μ] at h2
      refine (add_le_add_right h2 _).trans_eq ?_
      simp only [F, hc0, hc1]; field_simp; ring
    have h3 : (model G).look (fun y => y j0) 1 ((model G).V (fun y => y j0) 1 n) z a ≤ ∫ u, F u ∂γ := by
      have e2 := hm.2
      rw [hφ] at e2
      change _ = ∫ u, F u ∂γ at e2
      rw [← e2]
      have i2 := hm.1
      rw [hφ] at i2
      refine integral_mono (look_integrable hw mV bV z a) i2 fun y => ?_
      change _ * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y ≤ _
      rw [hφ]
      refine mul_le_mul_of_nonneg_right ?_ (by have := (model G).pred_nonneg z a y; rwa [show (model G).pred z a y = Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y from rfl, hφ] at this)
      simpa only [NNReal.coe_one, one_mul] using step y
    -- pay now
    have h4 : c ⬝ᵥ μ ≤ d * τ / 2 + μ ⬝ᵥ μ / (2 * τ) := by
      have : ∀ i, c i * μ i ≤ τ / 2 + μ i * μ i / (2 * τ) := fun i => by
        have a1 : c i * μ i ≤ |μ i| := by
          calc c i * μ i ≤ |c i * μ i| := le_abs_self _
            _ = |c i| * |μ i| := abs_mul _ _
            _ ≤ 1 * |μ i| := mul_le_mul_of_nonneg_right (h1 a i) (abs_nonneg _)
            _ = _ := one_mul _
        have a2 : 0 ≤ (|μ i| - τ) ^ 2 / (2 * τ) := by positivity
        have a3 : (|μ i| - τ) ^ 2 / (2 * τ) = μ i * μ i / (2 * τ) + τ / 2 - |μ i| := by
          rw [sub_sq, sq_abs]; field_simp; ring
        linarith
      calc c ⬝ᵥ μ ≤ ∑ i, (τ / 2 + μ i * μ i / (2 * τ)) := Finset.sum_le_sum fun i _ => this i
        _ = _ := by rw [Finset.sum_add_distrib, Finset.sum_const, ← Finset.sum_div, Finset.card_univ, nsmul_eq_mul, dotProduct]; ring
    -- growth of the squared length
    have h5 : (w ⬝ᵥ w) * σ ≤ s ^ 2 * d / G.v := by
      have a1 : w ⬝ᵥ w = (z.2.1.1 *ᵥ c ⬝ᵥ z.2.1.1 *ᵥ c) / σ ^ 2 := by
        rw [hw', Belief.gain, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← hσ]; field_simp
      have a2 := write_sq hP hs hz c
      have a3 : c ⬝ᵥ c ≤ d := by
        calc c ⬝ᵥ c ≤ ∑ _i : k, (1 : ℝ) := Finset.sum_le_sum fun i _ => by
              rw [← abs_mul_abs_self]; exact mul_le_one₀ (h1 a i) (abs_nonneg _) (h1 a i)
          _ = d := by simp [hd]
      have a4 := hz c
      have a5 : G.v ≤ σ := le_add_of_nonneg_right (form_nonneg hP c)
      have a6 : z.2.1.1 *ᵥ c ⬝ᵥ z.2.1.1 *ᵥ c ≤ s ^ 2 * d := by
        calc _ ≤ s * (s * (c ⬝ᵥ c)) := a2.trans (mul_le_mul_of_nonneg_left a4 hs.le)
          _ ≤ s * (s * d) := by gcongr
          _ = _ := by ring
      calc (w ⬝ᵥ w) * σ = (z.2.1.1 *ᵥ c ⬝ᵥ z.2.1.1 *ᵥ c) / σ := by rw [a1]; field_simp
        _ ≤ s ^ 2 * d / σ := by gcongr
        _ ≤ _ := by gcongr
    have h6 : c1 * (w ⬝ᵥ w) * σ ≤ c1 * (s ^ 2 * d / G.v) := by
      rw [mul_assoc]; exact mul_le_mul_of_nonneg_left h5 (by positivity)
    refine h3.trans ?_
    rw [eF]
    have h7 : c1 * (s ^ 2 * d / G.v) + s ^ 2 * d / G.v * (n * (n - 1) / 2) / (2 * τ) =
        s ^ 2 * d / G.v * (((n + 1 : ℕ) : ℝ) * (((n + 1 : ℕ) : ℝ) - 1) / 2) / (2 * τ) := by rw [hc1]; push_cast; field_simp; ring
    have h8 : c1 * (μ ⬝ᵥ μ) = n * (μ ⬝ᵥ μ / (2 * τ)) := by rw [hc1]; ring
    rw [← h7, h8, hc0]; push_cast; linarith

end Cube

/-- Corners of the cube. -/
def corner {k : Type*} (a : k → Bool) (i : k) : ℝ := if a i then 1 else -1

variable {k : Type*} [Fintype k] [DecidableEq k] [Nonempty k]

lemma top_corner (w : k → ℝ) : top corner w = ∑ i, |w i| := by
  refine le_antisymm (ciSup_le fun a => Finset.sum_le_sum fun i _ => ?_) ?_
  · unfold corner; split_ifs
    · rw [one_mul]; exact le_abs_self _
    · rw [neg_one_mul]; exact neg_le_abs _
  · refine le_trans (le_of_eq ?_) (le_top corner w fun i => decide (0 ≤ w i))
    refine Finset.sum_congr rfl fun i _ => ?_
    by_cases h : 0 ≤ w i
    · simp [corner, h, abs_of_nonneg h]
    · simp [corner, h, abs_of_neg (not_le.1 h)]

/-- The world of the lower bound: one number is observed per episode, and it is the pay. -/
def cubeWorld (k : Type*) [Fintype k] {v : ℝ} (hv : 0 < v) : Setup Unit (k → Bool) k Unit where
  φ _ a := corner a
  φ_meas := (measurable_of_countable (fun a : k → Bool => corner a)).comp measurable_snd
  v := v
  v_pos := hv
  move _ _ _ := ()
  move_meas := measurable_const

/-- Nothing known but the scale `s` of the weights' variance. -/
noncomputable def cubePrior (k : Type*) [Fintype k] [DecidableEq k] {s : ℝ} (hs : 0 < s) : Mem Unit k Unit :=
  ((), ⟨s • 1, Matrix.PosDef.one.smul hs⟩, 0)

/-- Full knowledge of the weights earns `d √(2 s / π)` per episode. -/
lemma cube_best {s : ℝ} (hs : 0 < s) : best corner () (cubePrior k hs) = Fintype.card k * √(2 * s / Real.pi) := by
  have hP := (cubePrior k hs).2.1.2
  rw [best_eq]
  simp only [top_corner, Finset.mul_sum]
  have e : ∀ i : k, ∀ w : k → ℝ, |w i| = (fun u : ℝ => |u|) (Pi.single i 1 ⬝ᵥ w) := fun i w => by simp
  have hi : ∀ i : k, Integrable fun w => Belief.normalVec (cubePrior k hs).2.1.1 (fun i => (cubePrior k hs).2.2 i ()) w * |w i| := fun i => by
    simp only [e i]; exact lin_integrable hP _ _
  rw [integral_finsetSum _ fun i _ => hi i]
  have h1 : ∀ i : k, ∫ w, Belief.normalVec (cubePrior k hs).2.1.1 (fun i => (cubePrior k hs).2.2 i ()) w * |w i| = √(2 * s / Real.pi) := fun i => by
    simp only [e i]
    rw [lin_integral hP _ _ continuous_abs.measurable, ← abs_mean hs]
    congr 2
    · simp [cubePrior]
    · simp [cubePrior, Matrix.mulVec, dotProduct, Pi.single_apply]
  rw [Finset.sum_congr rfl fun i _ => h1 i, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]

/-- **Every policy loses.** Noise variance `v`, `d` hidden weights, any number `N` of episodes: with the prior variance `v / (π N)` every
policy, randomized or not, using all it has seen, earns at least `d √(N v) / (√2 π)` less than full knowledge of the weights. -/
theorem every_policy_loses {v : ℝ} (hv : 0 < v) {N : ℕ} (hN : 1 ≤ N) (hs : 0 < v / (Real.pi * N)) (π : Policy (k → Bool) (Unit → ℝ)) :
    (model (cubeWorld k hv)).bayesReturn (fun y => y ()) 1 (cubePrior k hs) N π ≤
      N * best corner () (cubePrior k hs) - Fintype.card k * √(N * v) / (√2 * Real.pi) := by
  have hpi := Real.pi_pos
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hc1 : ∀ (a : k → Bool) i, |corner a i| ≤ 1 := fun a i => by unfold corner; split_ifs <;> simp
  have hB : ∀ (s : Unit) (a : k → Bool) i, |(cubeWorld k hv).φ s a i| ≤ 1 := fun _ a i => hc1 a i
  have h1 := (bayes_optimal (cubeWorld k hv) hB zero_le_one zero_le_one (measurable_pi_apply ()) coord_growth one_pos (cubePrior k hs) N).1.2 ⟨π, rfl⟩
  set s := v / (Real.pi * N) with hs'
  set R := √(N * v) with hR
  have hRp : 0 < R := Real.sqrt_pos.2 (by positivity)
  have hR2 : R ^ 2 = N * v := Real.sq_sqrt (by positivity)
  have h2p : 0 < √(2 : ℝ) := Real.sqrt_pos.2 two_pos
  have h22 : √(2 : ℝ) ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have h2 := V_le_length (x := corner) (j0 := ()) (G := cubeWorld k hv) (fun _ _ => rfl) hB zero_le_one hc1 hs
    (τ := R / (√2 * Real.pi * N)) (by positivity) N (cubePrior k hs) fun u => le_of_eq (by
      simp [cubePrior, Matrix.smul_mulVec, dotProduct_smul])
  have h0 : (fun i => (cubePrior k hs).2.2 i ()) ⬝ᵥ (fun i => (cubePrior k hs).2.2 i ()) = 0 := by simp [cubePrior, dotProduct]
  rw [h0, zero_div, add_zero] at h2
  have hbest : N * best corner () (cubePrior k hs) = Fintype.card k * (√2 * R / Real.pi) := by
    rw [cube_best]
    have : √(2 * s / Real.pi) = √2 * R / (Real.pi * N) := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity), hs']
      have : √2 * R / (Real.pi * N) * (√2 * R / (Real.pi * N)) = √2 ^ 2 * R ^ 2 / (Real.pi * N) ^ 2 := by ring
      rw [this, h22, hR2]; field_simp
    rw [this]; field_simp
  have hv' : (cubeWorld k hv).v = v := rfl
  have h3 : s ^ 2 * Fintype.card k / v * (N * (N - 1) / 2) / (2 * (R / (√2 * Real.pi * N))) ≤ Fintype.card k * (R / (2 * √2 * Real.pi)) := by
    calc _ ≤ s ^ 2 * Fintype.card k / v * (N * N / 2) / (2 * (R / (√2 * Real.pi * N))) := by gcongr; linarith
      _ = Fintype.card k * (N * v) * √2 / (4 * Real.pi * R) := by rw [hs']; field_simp; ring
      _ = Fintype.card k * (√2 ^ 2 * R ^ 2 / (4 * Real.pi * R * √2)) := by rw [← hR2]; field_simp
      _ = _ := by rw [h22]; field_simp; ring
  have h4 : N * (Fintype.card k * (R / (√2 * Real.pi * N)) / 2) = Fintype.card k * (R / (2 * √2 * Real.pi)) := by field_simp
  have h5 : Fintype.card k * (√2 * R / Real.pi) - Fintype.card k * R / (√2 * Real.pi) = 2 * (Fintype.card k * (R / (2 * √2 * Real.pi))) := by
    have : √2 * R / Real.pi = √2 ^ 2 * R / (√2 * Real.pi) := by field_simp
    rw [this, h22]; field_simp; ring
  rw [hv', h4] at h2
  rw [hbest, h5]
  linarith [h1.trans h2]

end Bamdp.Gaussian

#print axioms Bamdp.Gaussian.V_le_length
#print axioms Bamdp.Gaussian.cube_best
#print axioms Bamdp.Gaussian.every_policy_loses
