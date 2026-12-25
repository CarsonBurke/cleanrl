import BamdpLower
import BamdpReplanApprox
/-!
# Bonuses do not pay for information: worlds where a bounded bonus loses `√N` to the Bayes optimum

A bonus that is a multiple of a behaviour's own standard deviation skips a behaviour whose predicted pay is many standard deviations
below another's, however much its outcome tells about the rest. Here is a world, one for each `N` and bonus size `β`, where that costs a multiple of `√(N v)`:
two behaviours that differ by twice an unknown amount, and a third that almost certainly pays less than both but reveals that amount.

* `wary_le`: any rule that never gives up more than `β` standard deviations of predicted pay leaves the third behaviour alone and learns
  too little to earn from the difference.
* `optimism_loses`: an agent that replans over the plans "try one behaviour, then settle on the predicted best" beats it by
  `(3 √2 / (10 π)) √(N v)`, less `√v` times `3 β` and a logarithmic term. Hence so does the Bayes optimum; how close the replanning agent
  comes to it is not claimed.
* `log_bonus_loses`: so the bonus `logBonus`, which is polylogarithmically close to the Bayes optimum on a fixed prior
  (`log_bonus_plan_polylog`), is not when the world, features as well as prior, may depend on `N`.

The bound is positive only once `N` is large enough for the square root to beat the logarithm.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
set_option linter.unusedSectionVars false
namespace Bamdp.Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k] {S : Type*} [MeasurableSpace S]

section Any

variable {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] {x : A → k → ℝ} {j0 : m} {G : Setup S A k m} {B : ℝ}

/-- Predicted pay along `e` after trying `a`: it moves in proportion to the surprise. -/
lemma mean_move (hx : ∀ s a, G.φ s a = x a) (e : k → ℝ) (z : Mem S k m) (a : A) (y : m → ℝ) :
    e ⬝ᵥ (fun i => ((model G).upd z a y).2.2 i j0) =
      e ⬝ᵥ (fun i => z.2.2 i j0) + (y j0 - paid x j0 z a) * ((e ⬝ᵥ z.2.1.1 *ᵥ x a) / (G.v + var x z a)) := by
  change e ⬝ᵥ (fun i => Belief.stepS G.v (G.φ z.1 a) y z.2.1.1 z.2.2 i j0) = _
  rw [hx, Belief.stepS_col, dotProduct_add, dotProduct_smul, Belief.gain, dotProduct_smul, smul_eq_mul, smul_eq_mul, Belief.spread]
  change _ + (y j0 - paid x j0 z a) * ((G.v + var x z a)⁻¹ * _) = _
  ring

/-- Second moment of the prediction after one more episode. -/
lemma sq_step (hx : ∀ s a, G.φ s a = x a) (e : k → ℝ) (z : Mem S k m) (a : A) :
    Integrable (fun y => (e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0) ^ 2 * (model G).pred z a y) ∧
      ∫ y, (e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0) ^ 2 * (model G).pred z a y =
        (e ⬝ᵥ fun i => z.2.2 i j0) ^ 2 + (e ⬝ᵥ z.2.1.1 *ᵥ x a) ^ 2 / (G.v + var x z a) := by
  have hP := z.2.1.2
  have hσ0 : 0 < G.v + var x z a := add_pos_of_pos_of_nonneg G.v_pos (var_nonneg x z a)
  set M := e ⬝ᵥ fun i => z.2.2 i j0 with hM
  set g := (e ⬝ᵥ z.2.1.1 *ᵥ x a) / (G.v + var x z a) with hg
  let F : ℝ → ℝ := fun u => M ^ 2 + (2 * M * g) * (u - paid x j0 z a) + g ^ 2 * (u - paid x j0 z a) ^ 2
  set γ := gaussianReal (paid x j0 z a) (G.v + var x z a).toNNReal with hγ
  have iu : Integrable (fun u : ℝ => u) γ := (memLp_id_gaussianReal 1).integrable le_rfl
  have iu1 : Integrable (fun u : ℝ => u - paid x j0 z a) γ := iu.sub (integrable_const _)
  have iu2 : Integrable (fun u : ℝ => (u - paid x j0 z a) ^ 2) γ := ((memLp_id_gaussianReal 2).sub (memLp_const (paid x j0 z a))).integrable_sq
  have eu1 : ∫ u, (u - paid x j0 z a) ∂γ = 0 := by
    rw [integral_sub iu (integrable_const _), hγ, integral_id_gaussianReal]; simp
  have eu2 : ∫ u, (u - paid x j0 z a) ^ 2 ∂γ = G.v + var x z a := by
    have h2 := variance_fun_id_gaussianReal (μ := paid x j0 z a) (v := (G.v + var x z a).toNNReal)
    rw [variance_eq_integral measurable_id'.aemeasurable, integral_id_gaussianReal, Real.coe_toNNReal _ hσ0.le] at h2
    exact h2
  have j1 : Integrable (fun u => M ^ 2 + (2 * M * g) * (u - paid x j0 z a)) γ := (integrable_const _).add (iu1.const_mul _)
  have iF : Integrable F γ := j1.add (iu2.const_mul _)
  have eF : ∫ u, F u ∂γ = M ^ 2 + g ^ 2 * (G.v + var x z a) := by
    simp only [F]
    rw [integral_add j1 (iu2.const_mul _), integral_add (integrable_const _) (iu1.const_mul _), integral_const_mul, integral_const_mul, eu1, eu2]
    simp
  have hsp : Belief.spread G.v z.2.1.1 (G.φ z.1 a) = G.v + var x z a := by rw [hx]; rfl
  have hmu : (G.φ z.1 a ⬝ᵥ fun i => z.2.2 i j0) = paid x j0 z a := by rw [hx]; rfl
  have hm := pred_marginal (φ := G.φ z.1 a) G.v_pos hP z.2.2 j0 (F := F) (by rw [hsp, hmu]; exact iF)
  rw [hsp, hmu] at hm
  have ept : ∀ y, (e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0) ^ 2 * (model G).pred z a y = F (y j0) * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y := fun y => by
    rw [mean_move hx]; change _ * (model G).pred z a y = _ * (model G).pred z a y
    congr 1; simp only [F, ← hM, ← hg]; ring
  simp only [ept]
  refine ⟨hm.1, hm.2.trans (eF.trans ?_)⟩
  rw [hg]; field_simp

/-- Mean size of the prediction after one try, when it starts at `0`. -/
lemma abs_step (hx : ∀ s a, G.φ s a = x a) (e : k → ℝ) (z : Mem S k m) (a : A) (h0 : (e ⬝ᵥ fun i => z.2.2 i j0) = 0) :
    Integrable (fun y => |e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0| * (model G).pred z a y) ∧
      ∫ y, |e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0| * (model G).pred z a y =
        |e ⬝ᵥ z.2.1.1 *ᵥ x a| / (G.v + var x z a) * √(2 * (G.v + var x z a) / Real.pi) := by
  have hP := z.2.1.2
  have hσ0 : 0 < G.v + var x z a := add_pos_of_pos_of_nonneg G.v_pos (var_nonneg x z a)
  set g := (e ⬝ᵥ z.2.1.1 *ᵥ x a) / (G.v + var x z a) with hg
  let F : ℝ → ℝ := fun u => |g| * |u - paid x j0 z a|
  set γ := gaussianReal (paid x j0 z a) (G.v + var x z a).toNNReal with hγ
  have iu : Integrable (fun u : ℝ => u) γ := (memLp_id_gaussianReal 1).integrable le_rfl
  have iF : Integrable F γ := (iu.sub (integrable_const _)).abs.const_mul _
  have eF : ∫ u, F u ∂γ = |g| * √(2 * (G.v + var x z a) / Real.pi) := by
    have hmap : γ.map (fun u => u - paid x j0 z a) = gaussianReal 0 (G.v + var x z a).toNNReal := by
      rw [hγ, gaussianReal_map_sub_const, sub_self]
    simp only [F]
    rw [integral_const_mul, ← abs_mean hσ0, ← hmap, integral_map (by fun_prop) (by fun_prop)]
  have hsp : Belief.spread G.v z.2.1.1 (G.φ z.1 a) = G.v + var x z a := by rw [hx]; rfl
  have hmu : (G.φ z.1 a ⬝ᵥ fun i => z.2.2 i j0) = paid x j0 z a := by rw [hx]; rfl
  have hm := pred_marginal (φ := G.φ z.1 a) G.v_pos hP z.2.2 j0 (F := F) (by rw [hsp, hmu]; exact iF)
  rw [hsp, hmu] at hm
  have ept : ∀ y, |e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0| * (model G).pred z a y = F (y j0) * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y := fun y => by
    rw [mean_move hx, h0, zero_add, abs_mul]; change _ * (model G).pred z a y = _ * (model G).pred z a y
    simp only [F, ← hg]; ring
  simp only [ept]
  refine ⟨hm.1, hm.2.trans (eF.trans ?_)⟩
  rw [hg, abs_div, abs_of_pos hσ0]

/-- Playing one behaviour for the rest of life earns its predicted pay each time. -/
lemma settled (hx : ∀ s a, G.φ s a = x a) {bst : Mem S k m → A} (hbst : Measurable bst) (a : A) :
    ∀ n l, n ≤ l + 1 → ∀ z : Mem S k m, (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) n z (a, l) = n * paid x j0 z a := by
  intro n
  induction n with
  | zero => intro l _ z; simp [Env.planV]
  | succ n ih =>
    intro l hl z
    have e : ∀ z', (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) n z' ((trySettle hbst).next n (a, l) z') = n * paid x j0 z' a := fun z' => by
      rcases Nat.eq_zero_or_pos l with h | h
      · have : n = 0 := by omega
        subst this; simp [Env.planV]
      · have h2 : (trySettle hbst).next n (a, l) z' = (a, l - 1) := by simp [trySettle, h.ne']
        rw [h2]; exact ih (l - 1) (by omega) z'
    have h1 : (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) (n + 1) z (a, l) =
        (model G).look (fun y => y j0) 1 (fun z' => n * paid x j0 z' a) z a := by
      rw [← DensityModel.look_eq]
      simp only [Env.planV, e]; rfl
    rw [h1]
    have hp := pred_marginal (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2 j0 (F := fun u : ℝ => u + n * (paid x j0 z a +
      (u - paid x j0 z a) * (var x z a / (G.v + var x z a)))) (by
        have iu : Integrable (fun u : ℝ => u) (gaussianReal (G.φ z.1 a ⬝ᵥ fun i => z.2.2 i j0) (Belief.spread G.v z.2.1.1 (G.φ z.1 a)).toNNReal) :=
          (memLp_id_gaussianReal 1).integrable le_rfl
        exact iu.add (((integrable_const _).add ((iu.sub (integrable_const _)).mul_const _)).const_mul _))
    have hmu : (G.φ z.1 a ⬝ᵥ fun i => z.2.2 i j0) = paid x j0 z a := by rw [hx]; rfl
    have h3 : (model G).look (fun y => y j0) 1 (fun z' => n * paid x j0 z' a) z a = ∫ y : m → ℝ, (y j0 + n * (paid x j0 z a +
        (y j0 - paid x j0 z a) * (var x z a / (G.v + var x z a)))) * Belief.pred G.v (G.φ z.1 a) z.2.1.1 z.2.2 y := by
      refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
      have h4 := mean_move (j0 := j0) hx (x a) z a y
      change paid x j0 ((model G).upd z a y) a = paid x j0 z a + (y j0 - paid x j0 z a) * (var x z a / _) at h4
      simp only [NNReal.coe_one, one_mul, h4]; rfl
    rw [h3, hp.2, hmu]
    set γ := gaussianReal (paid x j0 z a) (Belief.spread G.v z.2.1.1 (G.φ z.1 a)).toNNReal with hγ
    have iu : Integrable (fun u : ℝ => u) γ := (memLp_id_gaussianReal 1).integrable le_rfl
    have i1 : Integrable (fun u : ℝ => (u - paid x j0 z a) * (var x z a / (G.v + var x z a))) γ := (iu.sub (integrable_const _)).mul_const _
    have i2 : Integrable (fun u : ℝ => paid x j0 z a + (u - paid x j0 z a) * (var x z a / (G.v + var x z a))) γ := (integrable_const _).add i1
    rw [integral_add iu (i2.const_mul _), integral_const_mul, integral_add (integrable_const _) i1, integral_mul_const,
      integral_sub iu (integrable_const _), hγ, integral_id_gaussianReal]
    simp; ring

/-- Try `a` once, then settle on what then looks best: its value is the pay predicted for `a` now and the mean of the best prediction
after. -/
lemma try_once (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {bst : Mem S k m → A} (hbst : Measurable bst)
    (hb : ∀ z a, paid x j0 z a ≤ paid x j0 z (bst z)) (a : A) (z : Mem S k m) (n : ℕ) {f : (m → ℝ) → ℝ}
    (hf : ∀ y, ∃ a', f y ≤ paid x j0 ((model G).upd z a y) a') (hfi : Integrable fun y => f y * (model G).pred z a y) :
    paid x j0 z a + n * ∫ y, f y * (model G).pred z a y ≤ (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) (n + 1) z (a, 0) := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have e : (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) (n + 1) z (a, 0) =
      (model G).look (fun y => y j0) 1 (fun z' => (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) n z' ((trySettle hbst).next n (a, 0) z')) z a := by
    rw [← DensityModel.look_eq]; rfl
  have mV : Measurable fun z' => (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) n z' ((trySettle hbst).next n (a, 0) z') :=
    (Env.measurable_planV hr n).comp (measurable_id.prodMk ((trySettle hbst).next_meas n (a, 0)))
  have bV := fun z' => abs_le_of_env (hw.nonneg n z') (Env.planV_le_envelope (F := trySettle hbst) (hw.envelope hr) n z' ((trySettle hbst).next n (a, 0) z'))
  have hpm := pred_mean (φ := G.φ z.1 a) G.v_pos z.2.1.2 z.2.2 j0
  have e2 : ∫ y : m → ℝ, y j0 * (model G).pred z a y = paid x j0 z a := hpm.2.trans (by rw [hx]; rfl)
  have hpi : Integrable fun y : m → ℝ => y j0 * (model G).pred z a y := hpm.1
  rw [e, ← e2, ← integral_const_mul, ← integral_add hpi (hfi.const_mul _)]
  refine integral_mono (hpi.add (hfi.const_mul _)) (look_integrable hw mV bV z a) fun y => ?_
  change y j0 * (model G).pred z a y + n * (f y * (model G).pred z a y) ≤ _
  rw [← mul_assoc, ← add_mul]
  refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
  have h1 : (trySettle hbst).next n (a, 0) ((model G).upd z a y) = (bst ((model G).upd z a y), n) := by simp [trySettle]
  dsimp only
  rw [h1, settled hx hbst _ n n (Nat.le_succ n)]
  obtain ⟨a', ha'⟩ := hf y
  simp only [NNReal.coe_one, one_mul]
  have := mul_le_mul_of_nonneg_left (ha'.trans (hb _ a')) (Nat.cast_nonneg (α := ℝ) n)
  linarith

end Any

/-! ### A probe that looks bad -/

section Probe

variable {x : Fin 3 → k → ℝ} {j0 : m} {G : Setup S (Fin 3) k m} {B : ℝ}

/-- Mean of how far the probe's pay lies above a level `c` well below any it is expected to reach. -/
noncomputable def hope (x : Fin 3 → k → ℝ) (j0 : m) (c : ℝ) (z : Mem S k m) : ℝ :=
  ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 (x 2 ⬝ᵥ w + c)

lemma hope_integrable (c : ℝ) (z : Mem S k m) :
    Integrable fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * max 0 (x 2 ⬝ᵥ w + c) := by
  refine aff_integrable (g := fun u => max 0 (u + c)) (D := |c|) (M := 1) z (x 2) (measurable_const.max (measurable_id.add_const c)) fun u => ?_
  rw [abs_of_nonneg (le_max_left _ _)]
  exact max_le (by positivity) (by linarith [le_abs_self u, le_abs_self c])

lemma hope_nonneg (c : ℝ) (z : Mem S k m) : 0 ≤ hope x j0 c z :=
  integral_nonneg fun _ => mul_nonneg (normalVec_nonneg _ _ _) (le_max_left _ _)

lemma le_hope (c : ℝ) (z : Mem S k m) : paid x j0 z 2 + c ≤ hope x j0 c z := by
  have hP := z.2.1.2
  have hn := Belief.normalVec_integral hP fun i => z.2.2 i j0
  have hl := lin_integrable' hP (fun i => z.2.2 i j0) (x 2)
  have e : paid x j0 z 2 + c = ∫ w, (Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * (x 2 ⬝ᵥ w) + Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * c) := by
    rw [integral_add hl (hn.1.mul_const _), integral_mul_const, hn.2, lin_mean hP, one_mul]; rfl
  rw [e]
  refine integral_mono (hl.add (hn.1.mul_const _)) (hope_integrable c z) fun w => ?_
  beta_reduce
  rw [← mul_add]
  exact mul_le_mul_of_nonneg_left (le_max_right _ _) (normalVec_nonneg _ _ _)

lemma hope_step (c : ℝ) (z : Mem S k m) (a : Fin 3) :
    Integrable (fun y => hope x j0 c ((model G).upd z a y) * (model G).pred z a y) ∧
      ∫ y, hope x j0 c ((model G).upd z a y) * (model G).pred z a y = hope x j0 c z := by
  have hd := belief_marginal z.2.1.2 z.2.2 j0 (hope_integrable (x := x) (j0 := j0) c z)
  have ht := tower (model G) z a (f := fun W => max 0 (x 2 ⬝ᵥ W j0 + c))
    (measurable_const.max ((((by fun_prop : Continuous fun w : k → ℝ => x 2 ⬝ᵥ w).measurable.comp (measurable_pi_apply j0))).add_const c)) hd.1
    fun W => (Belief.lik_integral G.v_pos W).1
  have eo : ∀ y, hope x j0 c ((model G).upd z a y) = ∫ W, (model G).belief ((model G).upd z a y) W * max 0 (x 2 ⬝ᵥ W j0 + c) := fun y =>
    (belief_marginal ((model G).upd z a y).2.1.2 _ j0 (hope_integrable (x := x) (j0 := j0) c ((model G).upd z a y))).2.symm
  simp only [eo]
  exact ⟨ht.1, ht.2.trans hd.2⟩

/-- Full knowledge is worth at most the size of the payoff along `e` plus the hope held for the probe. -/
lemma best_le_probe {e : k → ℝ} (h0 : x 0 = e) (h1 : x 1 = -e) {c τ : ℝ} (hc : 0 ≤ c) (hτ : 0 < τ) (z : Mem S k m) :
    best x j0 z ≤ τ / 2 + ((e ⬝ᵥ fun i => z.2.2 i j0) ^ 2 + e ⬝ᵥ z.2.1.1 *ᵥ e) / (2 * τ) + hope x j0 c z := by
  have hP := z.2.1.2
  set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
  have hn := Belief.normalVec_integral hP μ
  have hs := form_nonneg hP e
  -- second moment
  have m2 : Measurable fun u : ℝ => u ^ 2 := measurable_id.pow_const 2
  have hL : MemLp (fun u : ℝ => u) 2 (gaussianReal (e ⬝ᵥ μ) (e ⬝ᵥ z.2.1.1 *ᵥ e).toNNReal) := memLp_id_gaussianReal 2
  have e2 : ∫ w, Belief.normalVec z.2.1.1 μ w * (e ⬝ᵥ w) ^ 2 = (e ⬝ᵥ μ) ^ 2 + e ⬝ᵥ z.2.1.1 *ᵥ e := by
    rw [lin_integral hP μ e m2]
    have h2 := variance_eq_sub hL
    rw [variance_fun_id_gaussianReal, Real.coe_toNNReal _ hs, integral_id_gaussianReal] at h2
    simp only [Pi.pow_apply] at h2
    linarith
  have i2 : Integrable fun w => Belief.normalVec z.2.1.1 μ w * (e ⬝ᵥ w) ^ 2 := by
    by_cases he : e = 0
    · simp [he]
    by_contra hni
    rw [integral_undef hni] at e2
    have := form_pos hP he
    nlinarith [sq_nonneg (e ⬝ᵥ μ)]
  have iH := hope_integrable (x := x) (j0 := j0) c z
  have i1 : Integrable fun w => Belief.normalVec z.2.1.1 μ w * (τ / 2) := hn.1.mul_const _
  have i12 : Integrable fun w => Belief.normalVec z.2.1.1 μ w * (τ / 2) + Belief.normalVec z.2.1.1 μ w * (e ⬝ᵥ w) ^ 2 * (1 / (2 * τ)) :=
    i1.add (i2.mul_const _)
  rw [best_eq]
  calc _ ≤ ∫ w, (Belief.normalVec z.2.1.1 μ w * (τ / 2) + Belief.normalVec z.2.1.1 μ w * (e ⬝ᵥ w) ^ 2 * (1 / (2 * τ)) +
        Belief.normalVec z.2.1.1 μ w * max 0 (x 2 ⬝ᵥ w + c)) := by
        refine integral_mono (top_integrable x hP μ) (i12.add iH) fun w => ?_
        have hnn := normalVec_nonneg z.2.1.1 μ w
        have hsq : |e ⬝ᵥ w| ≤ τ / 2 + (e ⬝ᵥ w) ^ 2 * (1 / (2 * τ)) := by
          have a2 : 0 ≤ (|e ⬝ᵥ w| - τ) ^ 2 / (2 * τ) := by positivity
          have a3 : (|e ⬝ᵥ w| - τ) ^ 2 / (2 * τ) = (e ⬝ᵥ w) ^ 2 * (1 / (2 * τ)) + τ / 2 - |e ⬝ᵥ w| := by
            rw [sub_sq, sq_abs]; field_simp; ring
          linarith
        have htop : top x w ≤ τ / 2 + (e ⬝ᵥ w) ^ 2 * (1 / (2 * τ)) + max 0 (x 2 ⬝ᵥ w + c) := by
          have p1 := le_max_left 0 (x 2 ⬝ᵥ w + c)
          have p2 := le_max_right 0 (x 2 ⬝ᵥ w + c)
          refine ciSup_le fun a => ?_
          fin_cases a
          · change x 0 ⬝ᵥ w ≤ _; rw [h0]; linarith [le_abs_self (e ⬝ᵥ w)]
          · change x 1 ⬝ᵥ w ≤ _; rw [h1, neg_dotProduct]; linarith [neg_le_abs (e ⬝ᵥ w)]
          · change x 2 ⬝ᵥ w ≤ _; linarith [abs_nonneg (e ⬝ᵥ w)]
        exact (mul_le_mul_of_nonneg_left htop hnn).trans_eq (by ring)
    _ = _ := by
        rw [integral_add i12 iH, integral_add i1 (i2.mul_const _), integral_mul_const, integral_mul_const, hn.2, e2, hope]
        ring

/-- **A rule that never gives up more than `β` standard deviations of predicted pay** seldom pays for a probe that looks bad, and without the
probe it learns the payoff along `e` slowly. -/
theorem wary_le (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {e : k → ℝ} (h0 : x 0 = e) (h1 : x 1 = -e)
    (h : ℕ → Mem S k m → Fin 3) (hh : ∀ n, Measurable (h n)) {β s σ τ : ℝ} (hβ : 0 ≤ β) (hs : 0 ≤ s) (hσ : 0 < σ) (hτ : 0 < τ)
    {N : ℕ} (hi : ∀ n < N, ∀ z a, paid x j0 z a ≤ paid x j0 z (h (n + 1) z) + β * √(var x z (h (n + 1) z))) :
    ∀ n ≤ N, ∀ z : Mem S k m, e ⬝ᵥ z.2.1.1 *ᵥ e ≤ s → var x z 2 ≤ σ ^ 2 →
      (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z () ≤ n * (τ / 2 + (e ⬝ᵥ fun i => z.2.2 i j0) ^ 2 / (2 * τ)) +
        s ^ 2 / G.v * (n * (n - 1) / 2) / (2 * τ) + n * ((1 + s / (2 * τ * σ)) * hope x j0 ((β + 1) * σ) z) := by
  have hv := G.v_pos
  have hw := pay_growth (j0 := j0) hB hB0
  set κ := 1 + s / (2 * τ * σ) with hκ
  have hκ0 : 0 ≤ κ := by positivity
  set c := (β + 1) * σ with hc
  have hc0 : 0 ≤ c := by positivity
  intro n
  induction n with
  | zero => intro _ z _ _; simp [Env.planV]
  | succ n ih =>
    intro hn z hz hz2
    have hP := z.2.1.2
    set M := e ⬝ᵥ fun i => z.2.2 i j0 with hM
    have hH := hope_nonneg (x := x) (j0 := j0) c z
    have p0 : paid x j0 z 0 = M := by rw [paid, h0]
    have p1 : paid x j0 z 1 = -M := by rw [paid, h1, neg_dotProduct]
    by_cases ha : h (n + 1) z = 2
    · -- the probe is tried: rare, so grant full knowledge from here on
      have hge : -(β * σ) ≤ paid x j0 z 2 := by
        have q0 := hi n hn z 0
        have q1 := hi n hn z 1
        rw [ha, p0] at q0
        rw [ha, p1] at q1
        have q2 : β * √(var x z 2) ≤ β * σ := mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.2 ⟨hσ.le, hz2⟩) hβ
        linarith
      have hH1 : σ ≤ hope x j0 c z := by have := le_hope (x := x) (j0 := j0) c z; rw [hc] at this ⊢; linarith
      have hb := (solo_le_V hB hB0 h hh z (n + 1)).trans (V_le_best (j0 := j0) hx hB hB0 (n + 1) z)
      have hb2 := best_le_probe (j0 := j0) h0 h1 hc0 hτ z
      have q3 : (M ^ 2 + e ⬝ᵥ z.2.1.1 *ᵥ e) / (2 * τ) + hope x j0 c z ≤ M ^ 2 / (2 * τ) + κ * hope x j0 c z := by
        have r1 : (e ⬝ᵥ z.2.1.1 *ᵥ e) / (2 * τ) ≤ s / (2 * τ) := by gcongr
        have r2 : s / (2 * τ) ≤ s / (2 * τ * σ) * hope x j0 c z := by
          calc s / (2 * τ) = s / (2 * τ * σ) * σ := by field_simp
            _ ≤ _ := by gcongr
        rw [hκ, add_div]; linarith
      have q4 : best x j0 z ≤ τ / 2 + M ^ 2 / (2 * τ) + κ * hope x j0 c z := by linarith
      have q5 : 0 ≤ s ^ 2 / G.v * (((n + 1 : ℕ) : ℝ) * (((n + 1 : ℕ) : ℝ) - 1) / 2) / (2 * τ) := by push_cast; rw [add_sub_cancel_right]; positivity
      have q6 := mul_le_mul_of_nonneg_left q4 (Nat.cast_nonneg (α := ℝ) (n + 1))
      linarith
    · -- one of the two plain behaviours
      set a := h (n + 1) z with ha'
      have hpa : paid x j0 z a ≤ |M| := by
        have : a = 0 ∨ a = 1 := by revert ha; generalize a = b; fin_cases b <;> simp
        rcases this with h2 | h2 <;> rw [h2]
        · rw [p0]; exact le_abs_self _
        · rw [p1]; exact neg_le_abs _
      have hgrow : (e ⬝ᵥ z.2.1.1 *ᵥ x a) ^ 2 / (G.v + var x z a) ≤ s ^ 2 / G.v := by
        have hee := form_nonneg hP e
        have : a = 0 ∨ a = 1 := by revert ha; generalize a = b; fin_cases b <;> simp
        have h3 : (e ⬝ᵥ z.2.1.1 *ᵥ x a) ^ 2 = (e ⬝ᵥ z.2.1.1 *ᵥ e) ^ 2 := by
          rcases this with h2 | h2 <;> rw [h2]
          · rw [h0]
          · rw [h1, mulVec_neg, dotProduct_neg, neg_sq]
        rw [h3]
        have := var_nonneg x z a
        gcongr
        linarith
      have hsq := sq_step (j0 := j0) hx e z a
      have hho := hope_step (x := x) (G := G) (j0 := j0) c z a
      have hpm := pred_mean (φ := G.φ z.1 a) hv hP z.2.2 j0
      have hp1 := Belief.pred_integral (φ := G.φ z.1 a) hv hP z.2.2
      have i1 : Integrable fun y : m → ℝ => y j0 * (model G).pred z a y := hpm.1
      have e1 : ∫ y : m → ℝ, y j0 * (model G).pred z a y = paid x j0 z a := hpm.2.trans (by rw [hx]; rfl)
      have i2 : Integrable fun y : m → ℝ => (model G).pred z a y := hp1.1
      have e2 : ∫ y : m → ℝ, (model G).pred z a y = 1 := hp1.2
      set c0 := n * (τ / 2) + s ^ 2 / G.v * (n * (n - 1) / 2) / (2 * τ) with hc0'
      have hb := solo_bound (j0 := j0) hB hB0 h hh n
      let f2 : (m → ℝ) → ℝ := fun y => (e ⬝ᵥ fun i => ((model G).upd z a y).2.2 i j0) ^ 2 * (model G).pred z a y
      let f3 : (m → ℝ) → ℝ := fun y => hope x j0 c ((model G).upd z a y) * (model G).pred z a y
      have j1 : Integrable fun y : m → ℝ => y j0 * (model G).pred z a y + c0 * (model G).pred z a y := i1.add (i2.const_mul c0)
      have j2 : Integrable fun y : m → ℝ => y j0 * (model G).pred z a y + c0 * (model G).pred z a y + n / (2 * τ) * f2 y :=
        j1.add (hsq.1.const_mul (n / (2 * τ)))
      have j3 : Integrable fun y : m → ℝ => y j0 * (model G).pred z a y + c0 * (model G).pred z a y + n / (2 * τ) * f2 y + n * κ * f3 y :=
        j2.add (hho.1.const_mul (n * κ))
      have e4 : ∫ y : m → ℝ, (y j0 * (model G).pred z a y + c0 * (model G).pred z a y + n / (2 * τ) * f2 y + n * κ * f3 y) =
          paid x j0 z a + c0 + n / (2 * τ) * (M ^ 2 + (e ⬝ᵥ z.2.1.1 *ᵥ x a) ^ 2 / (G.v + var x z a)) + n * κ * hope x j0 c z := by
        rw [integral_add j2 (hho.1.const_mul (n * κ)), integral_add j1 (hsq.1.const_mul (n / (2 * τ))), integral_add i1 (i2.const_mul c0),
          integral_const_mul, integral_const_mul, integral_const_mul, e1, e2, mul_one]
        rw [show ∫ y, f2 y = _ from hsq.2]
        exact congrArg _ (congrArg _ hho.2)
      rw [solo_succ, ← ha']
      have step : (model G).look (fun y => y j0) 1 (fun z => (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z ()) z a ≤
          paid x j0 z a + c0 + n / (2 * τ) * (M ^ 2 + (e ⬝ᵥ z.2.1.1 *ᵥ x a) ^ 2 / (G.v + var x z a)) + n * κ * hope x j0 c z := by
        rw [← e4]
        refine integral_mono (look_integrable hw hb.1 hb.2 z a) j3 fun y => ?_
        have h3 := ih (Nat.le_of_succ_le hn) ((model G).upd z a y)
          ((step_form_le hv hP e).trans hz) ((step_form_le hv hP (x 2)).trans hz2)
        have hpn := (model G).pred_nonneg z a y
        have h4 := mul_le_mul_of_nonneg_right h3 hpn
        refine (show _ = y j0 * (model G).pred z a y + (model G).memory.planV (fun y => y j0) 1 (solo h hh) n ((model G).upd z a y) () *
          (model G).pred z a y by rw [NNReal.coe_one, one_mul, add_mul]).trans_le ((add_le_add_right h4 _).trans_eq ?_)
        simp only [f2, f3, hc0']; ring
      have habs : |M| ≤ τ / 2 + M ^ 2 / (2 * τ) := by
        have a2 : 0 ≤ (|M| - τ) ^ 2 / (2 * τ) := by positivity
        have a3 : (|M| - τ) ^ 2 / (2 * τ) = M ^ 2 / (2 * τ) + τ / 2 - |M| := by
          rw [sub_sq, sq_abs]; field_simp; ring
        linarith
      have hg2 : n / (2 * τ) * (M ^ 2 + (e ⬝ᵥ z.2.1.1 *ᵥ x a) ^ 2 / (G.v + var x z a)) ≤ n / (2 * τ) * (M ^ 2 + s ^ 2 / G.v) := by gcongr
      have hκH : 0 ≤ κ * hope x j0 c z := mul_nonneg hκ0 hH
      refine step.trans ?_
      have e5 : n / (2 * τ) * (s ^ 2 / G.v) + s ^ 2 / G.v * (n * (n - 1) / 2) / (2 * τ) =
          s ^ 2 / G.v * (((n + 1 : ℕ) : ℝ) * (((n + 1 : ℕ) : ℝ) - 1) / 2) / (2 * τ) := by push_cast; field_simp; ring
      have e6 : n / (2 * τ) * (M ^ 2 + s ^ 2 / G.v) = n * (M ^ 2 / (2 * τ)) + n / (2 * τ) * (s ^ 2 / G.v) := by ring
      rw [← e5]
      rw [e6] at hg2
      push_cast
      linarith

/-- The hope held at the start for a probe expected to cost `(β + 1 + ℓ)` of its standard deviations. -/
lemma hope_le {z : Mem S k m} {β σ ℓ : ℝ} (hσ : 0 < σ) (hℓ : 0 < ℓ) (hv : var x z 2 = σ ^ 2) (hp : paid x j0 z 2 = -((β + 1 + ℓ) * σ)) :
    hope x j0 ((β + 1) * σ) z ≤ 2 * σ / ℓ * Real.exp (-(ℓ ^ 2 / 2)) := by
  have h := excess_integral (x := x) j0 z hℓ 2
  have e : √(var x z 2) = σ := by rw [hv, Real.sqrt_sq hσ.le]
  rw [e] at h
  refine (integral_mono (hope_integrable _ z) h.1 fun w => ?_).trans h.2
  refine mul_le_mul_of_nonneg_left (max_le_max le_rfl ?_) (normalVec_nonneg _ _ _)
  rw [hp]
  have := le_abs_self (x 2 ⬝ᵥ w - -((β + 1 + ℓ) * σ))
  linarith

/-- **One try is worth it.** Value of trying the probe once and then settling on the better sign. -/
lemma probe_once (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {e : k → ℝ} (h0 : x 0 = e) (h1 : x 1 = -e)
    {bst : Mem S k m → Fin 3} (hbst : Measurable bst) (hb : ∀ z a, paid x j0 z a ≤ paid x j0 z (bst z)) {z : Mem S k m}
    (hM : (e ⬝ᵥ fun i => z.2.2 i j0) = 0) (n : ℕ) :
    paid x j0 z 2 + n * (|e ⬝ᵥ z.2.1.1 *ᵥ x 2| / (G.v + var x z 2) * √(2 * (G.v + var x z 2) / Real.pi)) ≤
      (model G).memory.planV (fun y => y j0) 1 (trySettle hbst) (n + 1) z (2, 0) := by
  have h2 := abs_step (j0 := j0) hx e z 2 hM
  rw [← h2.2]
  refine try_once hx hB hB0 hbst hb 2 z n (fun y => ?_) h2.1
  rcases le_or_gt 0 (e ⬝ᵥ fun i => ((model G).upd z 2 y).2.2 i j0) with h | h
  · exact ⟨0, by rw [abs_of_nonneg h, paid, h0]⟩
  · exact ⟨1, by rw [abs_of_neg h, paid, h1, neg_dotProduct]⟩

/-- A bonus between `0` and `β` standard deviations gives such a rule. -/
lemma wary_of_bonus {bon : ℕ → ℝ → ℝ} {β : ℝ} {n : ℕ} (hb0 : ∀ s, 0 ≤ s → 0 ≤ bon (n + 1) s)
    (hb : ∀ s, 0 ≤ s → bon (n + 1) s ≤ β * √s) {h : ℕ → Mem S k m → Fin 3}
    (hi : ∀ z a, paid x j0 z a + bon (n + 1) (var x z a) ≤ paid x j0 z (h (n + 1) z) + bon (n + 1) (var x z (h (n + 1) z)))
    (z : Mem S k m) (a : Fin 3) : paid x j0 z a ≤ paid x j0 z (h (n + 1) z) + β * √(var x z (h (n + 1) z)) := by
  linarith [hi z a, hb0 _ (var_nonneg x z a), hb _ (var_nonneg x z (h (n + 1) z))]

end Probe

/-! ### The instance -/

/-- Features: a payoff `w false` taken with either sign, and a probe that multiplies it by `L` at a cost of `C` times the known `w true`. -/
def probeX (L C : ℝ) (a : Fin 3) (i : Bool) : ℝ := ![if i then 0 else 1, if i then 0 else -1, if i then -C else L] a

def probeWorld {v : ℝ} (hv : 0 < v) (L C : ℝ) : Setup Unit (Fin 3) Bool Unit where
  φ _ a := probeX L C a
  φ_meas := (measurable_of_countable (fun a : Fin 3 => probeX L C a)).comp measurable_snd
  v := v
  v_pos := hv
  move _ _ _ := ()
  move_meas := measurable_const

noncomputable def probePrior {s ε : ℝ} (hs : 0 < s) (hε : 0 < ε) : Mem Unit Bool Unit :=
  ((), ⟨Matrix.diagonal fun i => if i then ε else s, Matrix.PosDef.diagonal fun i => by cases i <;> simp [hs, hε]⟩, fun i _ => if i then 1 else 0)

section Numbers

variable {L C s ε : ℝ} (hs : 0 < s) (hε : 0 < ε)

lemma probe_neg : probeX L C 1 = -probeX L C 0 := by ext i; cases i <;> simp [probeX]
lemma probe_own : probeX L C 0 ⬝ᵥ (probePrior hs hε).2.1.1 *ᵥ probeX L C 0 = s := by
  simp [probeX, probePrior, Matrix.mulVec_diagonal, dotProduct]
lemma probe_cross : probeX L C 0 ⬝ᵥ (probePrior hs hε).2.1.1 *ᵥ probeX L C 2 = s * L := by
  simp [probeX, probePrior, Matrix.mulVec_diagonal, dotProduct]
lemma probe_var : var (probeX L C) (probePrior hs hε) 2 = L ^ 2 * s + C ^ 2 * ε := by
  simp [var, probeX, probePrior, Matrix.mulVec_diagonal, dotProduct]; ring
lemma probe_paid : paid (probeX L C) () (probePrior hs hε) 2 = -C := by simp [paid, probeX, probePrior, dotProduct]
lemma probe_mean : (probeX L C 0 ⬝ᵥ fun i => (probePrior hs hε).2.2 i ()) = 0 := by simp [probeX, probePrior, dotProduct]

end Numbers

set_option maxHeartbeats 1000000 in
/-- In that world the plan "try the third behaviour once, then settle" is worth more than any wary rule earns. `optimism_loses` is the same for the
agent that replans over such plans. -/
theorem probe_beats_bonus {v : ℝ} (hv : 0 < v) {N : ℕ} (hN : 1 ≤ N) {β : ℝ} (hβ : 0 ≤ β) :
    ∃ (G : Setup Unit (Fin 3) Bool Unit) (x : Fin 3 → Bool → ℝ) (z0 : Mem Unit Bool Unit), G.v = v ∧ (∀ s a, G.φ s a = x a) ∧
      (∀ a, var x z0 a ≤ 21 / 4 * v) ∧ ∀ (h : ℕ → Mem Unit Bool Unit → Fin 3) (hh : ∀ n, Measurable (h n)),
      (∀ n < N, ∀ z a, paid x () z a ≤ paid x () z (h (n + 1) z) + β * √(var x z (h (n + 1) z))) →
      ∀ (bst : Mem Unit Bool Unit → Fin 3) (hbst : Measurable bst), (∀ z a, paid x () z a ≤ paid x () z (bst z)) →
      (model G).bayesReturn (fun y => y ()) 1 z0 N ((model G).play z0 N h hh) +
          (3 * √2 / (10 * Real.pi) * √(N * v) - √v * (3 * (β + √(2 * Real.log (N + 1))) + 10)) ≤
        (model G).memory.planV (fun y => y ()) 1 (trySettle hbst) N z0 (2, 0) := by
  have hpi := Real.pi_pos
  have hpi3 := Real.two_le_pi
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  set M : ℝ := ((n + 1 : ℕ) : ℝ) with hM
  have hMn : M = n + 1 := by rw [hM]; push_cast; rfl
  have hM1 : 1 ≤ M := by rw [hMn]; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  have hMp : 0 < M := by linarith
  set ℓ := √(2 * Real.log (M + 1)) with hℓ
  have hlog : 1 ≤ 2 * Real.log (M + 1) := log_two_ge.trans (by
    have : Real.log 2 ≤ Real.log (M + 1) := Real.log_le_log two_pos (by linarith)
    linarith)
  have hℓ1 : 1 ≤ ℓ := Real.one_le_sqrt.2 hlog
  have hℓ2 : ℓ ^ 2 = 2 * Real.log (M + 1) := Real.sq_sqrt (by linarith)
  set u := √v with hu
  have hup : 0 < u := Real.sqrt_pos.2 hv
  have hu2 : u ^ 2 = v := Real.sq_sqrt hv.le
  set R := √(M * v) with hR
  have hRp : 0 < R := Real.sqrt_pos.2 (by positivity)
  have hR2 : R ^ 2 = M * v := Real.sq_sqrt (by positivity)
  have hRu : u ≤ R := Real.sqrt_le_sqrt (by nlinarith)
  have hRM : R ≤ M * u := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    rw [mul_pow, hu2]; nlinarith [mul_nonneg hMp.le hv.le]
  have h2p : 0 < √(2 : ℝ) := Real.sqrt_pos.2 two_pos
  have h22 : √(2 : ℝ) ^ 2 = 2 := Real.sq_sqrt two_pos.le
  have h2u : √(2 : ℝ) ≤ 3 / 2 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  set σ := √(21 / 4 * v) with hσ
  have hσp : 0 < σ := Real.sqrt_pos.2 (by positivity)
  have hσ2 : σ ^ 2 = 21 / 4 * v := Real.sq_sqrt (by positivity)
  have hσu : σ ≤ 23 / 10 * u := Real.sqrt_le_iff.2 ⟨by positivity, by rw [mul_pow, hu2]; nlinarith⟩
  set C := (β + 1 + ℓ) * σ with hC
  have hCp : 0 < C := by positivity
  set s := v / (Real.pi * M) with hs'
  have hs : 0 < s := by positivity
  set L := √(4 * v / s) with hL
  have hLp : 0 < L := Real.sqrt_pos.2 (by positivity)
  have hL2 : L ^ 2 = 4 * v / s := Real.sq_sqrt (by positivity)
  set ε := 5 * v / (4 * C ^ 2) with hε'
  have hε : 0 < ε := by positivity
  have hvar : var (probeX L C) (probePrior hs hε) 2 = σ ^ 2 := by
    rw [probe_var, hL2, hσ2, hε']; field_simp; ring
  have hx : ∀ (s : Unit) a, (probeWorld hv L C).φ s a = probeX L C a := fun _ _ => rfl
  have hB : ∀ (s : Unit) a i, |(probeWorld hv L C).φ s a i| ≤ 1 + C + L := fun _ a i => by
    change |probeX L C a i| ≤ _
    fin_cases a <;> cases i <;> simp [probeX, abs_of_pos hCp, abs_of_pos hLp] <;> linarith
  have hB0 : 0 ≤ 1 + C + L := by positivity
  have hsv : s ≤ v := div_le_self hv.le (by nlinarith)
  refine ⟨probeWorld hv L C, probeX L C, probePrior hs hε, rfl, hx, fun a => ?_, fun h hh hi bst hbst hb => ?_⟩
  · fin_cases a
    · change probeX L C 0 ⬝ᵥ _ *ᵥ probeX L C 0 ≤ _
      rw [probe_own]; linarith
    · change probeX L C 1 ⬝ᵥ _ *ᵥ probeX L C 1 ≤ _
      rw [probe_neg, mulVec_neg, dotProduct_neg, neg_dotProduct, neg_neg, probe_own]; linarith
    · exact (hvar.trans hσ2).le
  -- the rule
  set τ := R / (√2 * Real.pi * M) with hτ
  have hτp : 0 < τ := by positivity
  have hrule := wary_le (j0 := ()) (G := probeWorld hv L C) hx hB hB0 (e := probeX L C 0) rfl probe_neg h hh hβ hs.le hσp hτp hi (n + 1) le_rfl
    (probePrior hs hε) (probe_own hs hε).le hvar.le
  rw [probe_mean, ← hM] at hrule
  have hhope := hope_le (x := probeX L C) (j0 := ()) (β := β) hσp (by linarith : 0 < ℓ) hvar (by rw [probe_paid])
  have hhope2 : hope (probeX L C) () ((β + 1) * σ) (probePrior hs hε) ≤ 2 * σ / M := by
    refine hhope.trans ?_
    rw [hℓ2, show -(2 * Real.log (M + 1) / 2) = -Real.log (M + 1) by ring, Real.exp_neg, Real.exp_log (by linarith)]
    have a1 : 2 * σ / ℓ ≤ 2 * σ := div_le_self (by positivity) hℓ1
    have a2 : (M + 1)⁻¹ ≤ M⁻¹ := inv_anti₀ hMp (by linarith)
    calc 2 * σ / ℓ * (M + 1)⁻¹ ≤ 2 * σ * M⁻¹ := mul_le_mul a1 a2 (by positivity) (by positivity)
      _ = _ := by rw [div_eq_mul_inv]
  have hτs : s / τ ≤ 3 / 2 * u := by
    have : s / τ = √2 * (R ^ 2 / M) / R := by rw [hR2, hs', hτ]; field_simp
    rw [this]
    calc √2 * (R ^ 2 / M) / R = √2 * (R / M) := by field_simp
      _ ≤ 3 / 2 * u := mul_le_mul h2u ((div_le_iff₀ hMp).2 (by linarith)) (by positivity) (by norm_num)
  have r3 : M * ((1 + s / (2 * τ * σ)) * hope (probeX L C) () ((β + 1) * σ) (probePrior hs hε)) ≤ 2 * σ + 3 / 2 * u := by
    calc _ ≤ M * ((1 + s / (2 * τ * σ)) * (2 * σ / M)) := by gcongr
      _ = 2 * σ + s / τ := by field_simp
      _ ≤ _ := by linarith
  have r1 : M * (τ / 2 + 0 ^ 2 / (2 * τ)) = √2 * R / (4 * Real.pi) := by
    have : √2 * R / (4 * Real.pi) = √2 ^ 2 * R / (4 * Real.pi * √2) := by field_simp
    rw [this, h22, hτ]; field_simp; ring
  have r2 : s ^ 2 / (probeWorld hv L C).v * (M * (M - 1) / 2) / (2 * τ) ≤ √2 * R / (4 * Real.pi) := by
    change s ^ 2 / v * (M * (M - 1) / 2) / (2 * τ) ≤ _
    calc s ^ 2 / v * (M * (M - 1) / 2) / (2 * τ) ≤ s ^ 2 / v * (M * M / 2) / (2 * τ) := by gcongr; linarith
      _ = √2 * (M * v) / (4 * Real.pi * R) := by rw [hs', hτ]; field_simp; ring
      _ = _ := by rw [← hR2]; field_simp
  rw [r1] at hrule
  -- the plan
  have hplan := probe_once (j0 := ()) (G := probeWorld hv L C) hx hB hB0 (e := probeX L C 0) rfl probe_neg hbst hb (probe_mean hs hε) n
  rw [probe_paid, probe_cross, hvar] at hplan
  have hval : |s * L| / ((probeWorld hv L C).v + σ ^ 2) * √(2 * ((probeWorld hv L C).v + σ ^ 2) / Real.pi) = 4 * √2 * R / (5 * Real.pi * M) := by
    change |s * L| / (v + σ ^ 2) * √(2 * (v + σ ^ 2) / Real.pi) = _
    rw [abs_of_pos (by positivity), ← sq_eq_sq₀ (by positivity) (by positivity), mul_pow, div_pow, mul_pow, hL2,
      Real.sq_sqrt (show 0 ≤ 2 * (v + σ ^ 2) / Real.pi by positivity), hσ2]
    have : (4 * √2 * R / (5 * Real.pi * M)) ^ 2 = 16 * √2 ^ 2 * R ^ 2 / (5 * Real.pi * M) ^ 2 := by ring
    rw [this, h22, hR2, hs']; field_simp; ring
  rw [hval] at hplan
  have p1 : 4 * √2 * R / (5 * Real.pi) - u ≤ n * (4 * √2 * R / (5 * Real.pi * M)) := by
    have a1 : (n : ℝ) = M - 1 := by linarith
    have a2 : (M - 1) * (4 * √2 * R / (5 * Real.pi * M)) = 4 * √2 * R / (5 * Real.pi) - 4 * √2 / (5 * Real.pi) * (R / M) := by field_simp
    have a3 : 4 * √2 / (5 * Real.pi) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
    have a4 : R / M ≤ u := (div_le_iff₀ hMp).2 (by linarith)
    have a5 : 4 * √2 / (5 * Real.pi) * (R / M) ≤ 1 * u := mul_le_mul a3 a4 (by positivity) zero_le_one
    rw [a1, a2]; linarith
  have h5 := hplan
  rw [return_solo hB hB0]
  have f1 : 3 * √2 / (10 * Real.pi) * R = 4 * √2 * R / (5 * Real.pi) - 2 * (√2 * R / (4 * Real.pi)) := by field_simp; ring
  have f2 : C ≤ (β + 1 + ℓ) * (23 / 10 * u) := mul_le_mul_of_nonneg_left hσu (by positivity)
  rw [f1]
  nlinarith [mul_nonneg hβ hup.le, mul_nonneg (by linarith : 0 ≤ ℓ) hup.le]

/-- **Optimism of any bounded size loses the square root of `N` to the Bayes optimum, and replanning wins it back.** For every noise
variance `v`, length of life `N` and `β` there is a world with three behaviours, prior pay variances at most `21 v / 4`, in which any rule
that never gives up more than `β` standard deviations of predicted pay earns at least `(3 √2 / (10 π)) √(N v)`, less
`√v (3 (β + √(2 log (N + 1))) + 10)`, below an agent that replans over the plans "try one behaviour, then settle". The Bayes optimum earns at
least as much as that agent. -/
theorem optimism_loses {v : ℝ} (hv : 0 < v) {N : ℕ} (hN : 1 ≤ N) {β : ℝ} (hβ : 0 ≤ β) :
    ∃ (G : Setup Unit (Fin 3) Bool Unit) (x : Fin 3 → Bool → ℝ) (z0 : Mem Unit Bool Unit), G.v = v ∧ (∀ s a, G.φ s a = x a) ∧
      (∀ a, var x z0 a ≤ 21 / 4 * v) ∧ ∀ (h : ℕ → Mem Unit Bool Unit → Fin 3) (hh : ∀ n, Measurable (h n)),
      (∀ n < N, ∀ z a, paid x () z a ≤ paid x () z (h (n + 1) z) + β * √(var x z (h (n + 1) z))) →
      ∀ (bst : Mem Unit Bool Unit → Fin 3) (hbst : Measurable bst), (∀ z a, paid x () z a ≤ paid x () z (bst z)) →
      ∀ (g : ℕ → Mem Unit Bool Unit → Fin 3 × ℕ) (hg : IsGreedy ((model G).memory.planV (fun y => y ()) 1 (trySettle hbst)) g),
      (model G).bayesReturn (fun y => y ()) 1 z0 N ((model G).play z0 N h hh) +
          (3 * √2 / (10 * Real.pi) * √(N * v) - √v * (3 * (β + √(2 * Real.log (N + 1))) + 10)) ≤
        (model G).bayesReturn (fun y => y ()) 1 z0 N
          ((model G).play z0 N (fun n z => (trySettle hbst).act n (g n z) z) (Env.measurable_replan hg)) := by
  obtain ⟨G, x, z0, hGv, hx, hvar, H⟩ := probe_beats_bonus hv hN hβ
  refine ⟨G, x, z0, hGv, hx, hvar, fun h hh hi bst hbst hb g hg => (H h hh hi bst hbst hb).trans ?_⟩
  obtain ⟨B, hB0, hB⟩ : ∃ B, 0 ≤ B ∧ ∀ s a i, |G.φ s a i| ≤ B :=
    ⟨∑ p : Fin 3 × Bool, |x p.1 p.2|, Finset.sum_nonneg fun _ _ => abs_nonneg _, fun s a i => by
      rw [hx]; exact Finset.single_le_sum (f := fun p : Fin 3 × Bool => |x p.1 p.2|) (fun _ _ => abs_nonneg _) (Finset.mem_univ (a, i))⟩
  have hw := pay_growth (j0 := ()) (G := G) hB hB0
  have hr : Measurable fun y : Unit → ℝ => y () := measurable_pi_apply ()
  have h4 := Env.planV_le_ret_replan (N := N) (x0 := z0) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hg (2, 0)
  rw [← DensityModel.bayesReturn_eq one_pos hr hw] at h4
  exact h4

/-- **The rule that is polylogarithmic on a fixed prior loses the square root of `N` when the features and
prior may depend on `N`.** -/
theorem log_bonus_loses {v : ℝ} (hv : 0 < v) {N : ℕ} (hN : 1 ≤ N) :
    ∃ (G : Setup Unit (Fin 3) Bool Unit) (x : Fin 3 → Bool → ℝ) (z0 : Mem Unit Bool Unit), G.v = v ∧ (∀ s a, G.φ s a = x a) ∧
      (∀ a, var x z0 a ≤ 21 / 4 * v) ∧ ∀ (h : ℕ → Mem Unit Bool Unit → Fin 3) (hh : ∀ n, Measurable (h n)),
      (∀ n z a, paid x () z a + logBonus (n + 1) (var x z a) ≤ paid x () z (h (n + 1) z) + logBonus (n + 1) (var x z (h (n + 1) z))) →
      3 * √2 / (10 * Real.pi) * √(N * v) - √v * (6 * √(2 * Real.log (N + 1)) + 10) ≤
        (model G).V (fun y => y ()) 1 N z0 - (model G).bayesReturn (fun y => y ()) 1 z0 N ((model G).play z0 N h hh) := by
  obtain ⟨G, x, z0, hGv, hx, hvar, H⟩ := optimism_loses hv hN (Real.sqrt_nonneg (2 * Real.log ((N : ℝ) + 1)))
  refine ⟨G, x, z0, hGv, hx, hvar, fun h hh hi => ?_⟩
  obtain ⟨B, hB0, hB⟩ : ∃ B, 0 ≤ B ∧ ∀ s a i, |G.φ s a i| ≤ B :=
    ⟨∑ p : Fin 3 × Bool, |x p.1 p.2|, Finset.sum_nonneg fun _ _ => abs_nonneg _, fun s a i => by
      rw [hx]; exact Finset.single_le_sum (f := fun p : Fin 3 × Bool => |x p.1 p.2|) (fun _ _ => abs_nonneg _) (Finset.mem_univ (a, i))⟩
  obtain ⟨bst, hbst⟩ := exists_greedy (Q := fun _ (z : Mem Unit Bool Unit) a => paid x () z a) fun _ a => paid_meas a
  obtain ⟨g, hg⟩ := Env.exists_greedy_trySettle (E := (model G).memory) (γ := 1) (hbest := hbst.meas 0) (measurable_pi_apply ())
  have h1 := H h hh (fun n hn z a => wary_of_bonus (bon := logBonus) (fun s _ => by unfold logBonus; positivity)
    (fun s _ => mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (Real.log_le_log (by positivity) (by
      have : ((n + 1 : ℕ) : ℝ) ≤ N := by exact_mod_cast hn
      linarith)) zero_le_two)) (Real.sqrt_nonneg _)) (hi n) z a) (bst 0) (hbst.meas 0) (fun z a => hbst.le 0 z a) g hg
  have h2 := (bayes_optimal G hB hB0 zero_le_one (measurable_pi_apply ()) coord_growth one_pos z0 N).1.2
    ⟨(model G).play z0 N (fun n z => (trySettle (hbst.meas 0)).act n (g n z) z) (Env.measurable_replan hg), rfl⟩
  have h3 := h1.trans h2
  linarith

end Bamdp.Gaussian

#print axioms Bamdp.Gaussian.wary_le
#print axioms Bamdp.Gaussian.probe_once
#print axioms Bamdp.Gaussian.probe_beats_bonus
#print axioms Bamdp.Gaussian.optimism_loses
#print axioms Bamdp.Gaussian.log_bonus_loses
