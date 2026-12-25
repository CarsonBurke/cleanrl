import BamdpPolylog

/-!
# What the capped and the uncapped variance bonus lose against the Bayes optimum on a fixed prior

One behaviour of known pay `0`, one of unknown pay with a centred Gaussian prior of variance `s`; noise `v`; `N` episodes. The Bayes optimum
is within `K log N ^ 2` of full knowledge (`V_ge_best`). Three rules are not.

* `variance_bonus_loses_sqrt`: the bonus `t / 2` times the variance, `t` of order `√N`, loses at least a constant times `√N` against the
  Bayes optimum. It keeps trying a bad behaviour until the evidence against it is `t v / 2`.
* `bounded_optimism_gap`: any positive bonus of at most `β` standard deviations forgoes at least `v / (2 π √(v + s))` times
  `exp (-(1 + v / s) (β + 3) ^ 2 / 2)` per episode. One unlucky first outcome makes it give up on a good behaviour for life.
* `capped_bonus_loses`: so the capped rule of `BamdpSharp`, whose cap is about `√(log N)` standard deviations where wide priors ask for about `√(2 log N)`,
  loses more than `N ^ α` against the Bayes optimum for every `0 ≤ α < 1/2 - v / (2 s)`, if its weight `t` is at most a multiple of `√N`. This
  needs `s > v`. `capped_bonus_near_bayes_optimal` does not cover this world, as it asks for a nonzero feature on every behaviour.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
  {S : Type*} [MeasurableSpace S]

/-! ### Rules -/

section Rule

variable {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A]
  {x : A → k → ℝ} {j0 : m} {G : Setup S A k m} {B : ℝ}

/-- A rule for choosing from the memory and the episodes left, as a family of one plan. -/
def solo (h : ℕ → Mem S k m → A) (hh : ∀ n, Measurable (h n)) : Plans Unit (Mem S k m) A where
  act n _ z := h n z
  next _ p _ := p
  act_meas n := (hh n).comp measurable_snd
  next_meas _ _ := measurable_const

/-- What a rule earns is the value of its plan. -/
lemma return_solo (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (h : ℕ → Mem S k m → A) (hh : ∀ n, Measurable (h n)) (z0 : Mem S k m) (N : ℕ) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N h hh) =
      (model G).memory.planV (fun y => y j0) 1 (solo h hh) N z0 () := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  have hb : IsGreedy ((model G).memory.planV (fun y => y j0) 1 (solo h hh)) fun _ _ => () :=
    ⟨fun _ => measurable_const, fun _ _ _ => le_rfl⟩
  have e : claimed ((model G).memory.planV (fun y => y j0) 1 (solo h hh)) = fun n z =>
      (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z () := by
    funext n z
    cases n with
    | zero => simp [Env.planV, claimed]
    | succ n => exact hb.claimed_eq n z
  have h1 := Env.ret_replan_eq (N := N) (x0 := z0) (hw.envelope hr) one_pos hr ENNReal.ofReal_ne_top hb
  rw [e, Finset.sum_eq_zero, add_zero, ← DensityModel.bayesReturn_eq one_pos hr hw] at h1
  · exact h1
  · intro j _
    refine mul_eq_zero_of_right _ (integral_eq_zero_of_ae (Filter.Eventually.of_forall fun h' => ?_))
    exact sub_self _

/-- One step of a rule's value. -/
lemma solo_succ (h : ℕ → Mem S k m → A) (hh : ∀ n, Measurable (h n)) (n : ℕ) (z : Mem S k m) :
    (model G).memory.planV (fun y => y j0) 1 (solo h hh) (n + 1) z () =
      (model G).look (fun y => y j0) 1 (fun z => (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z ()) z (h (n + 1) z) := by
  rw [← DensityModel.look_eq]; rfl

lemma solo_le_V (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (h : ℕ → Mem S k m → A) (hh : ∀ n, Measurable (h n)) (z0 : Mem S k m) (N : ℕ) :
    (model G).memory.planV (fun y => y j0) 1 (solo h hh) N z0 () ≤ (model G).V (fun y => y j0) 1 N z0 := by
  rw [← return_solo hB hB0]
  exact (bayes_optimal G hB hB0 zero_le_one (measurable_pi_apply j0) coord_growth one_pos z0 N).1.2 ⟨_, rfl⟩

lemma solo_bound (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (h : ℕ → Mem S k m → A) (hh : ∀ n, Measurable (h n)) (n : ℕ) :
    Measurable (fun z => (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z ()) ∧
      ∀ z, |(model G).memory.planV (fun y => y j0) 1 (solo h hh) n z ()| ≤ coef 1 (rate G B 1) (Fintype.card m) 0 n * size 1 z := by
  have hr : Measurable fun y : m → ℝ => y j0 := measurable_pi_apply j0
  have hw := pay_growth (j0 := j0) hB hB0
  exact ⟨(Env.measurable_planV hr n).comp (measurable_id.prodMk measurable_const), fun z =>
    abs_le_of_env (hw.nonneg n z) (Env.planV_le_envelope (hw.envelope hr) n z ())⟩

lemma paid_meas (a : A) : Measurable fun z : Mem S k m => paid x j0 z a :=
  meas_dot measurable_const (Measurable.of_eval fun i => meas_entry measurable_snd.snd i j0)

lemma var_meas (a : A) : Measurable fun z : Mem S k m => var x z a :=
  meas_dot measurable_const (meas_mulVec (measurable_subtypeVal.comp measurable_snd.fst) measurable_const)

/-- **The Bayes optimum loses only `log N ^ 2` to full knowledge**, for a fixed prior. -/
theorem V_ge_best (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) (z0 : Mem S k m) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ N : ℕ, 1 ≤ N → N * best x j0 z0 - K * Real.log (N + 1) ^ 2 ≤ (model G).V (fun y => y j0) 1 N z0 := by
  obtain ⟨K, hK0, hK⟩ := log_bonus_plan_polylog (P := Unit) (j0 := j0) hx hB hB0 z0
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun n (z : Mem S k m) a => paid x j0 z a + logBonus n (var x z a)) fun n a =>
    (paid_meas a).add ((var_meas a).sqrt.const_mul _)
  refine ⟨K, hK0, fun N hN => (hK (solo g hg.meas) () (fun _ _ => rfl) (fun n z a => hg.le (n + 1) z a) N hN).trans
    (solo_le_V hB hB0 g hg.meas z0 N)⟩

end Rule

/-! ### One behaviour of known pay `0`, one of unknown pay -/

section Two

variable {x : Bool → k → ℝ} {j0 : m} {G : Setup S Bool k m} {B : ℝ}

lemma top_two (h0 : x false = 0) (w : k → ℝ) : top x w = max 0 (x true ⬝ᵥ w) := by
  refine le_antisymm (ciSup_le fun a => ?_) (max_le ?_ (le_top x w true))
  · cases a
    · rw [h0, zero_dotProduct]; exact le_max_left _ _
    · exact le_max_right _ _
  · simpa [h0] using le_top x w false

lemma aff_integrable (z : Mem S k m) (c : k → ℝ) {g : ℝ → ℝ} (hg : Measurable g) {M D : ℝ} (h : ∀ u, |g u| ≤ D + M * |u|) :
    Integrable fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * g (c ⬝ᵥ w) := by
  have hn := Belief.normalVec_integral z.2.1.2 (fun i => z.2.2 i j0)
  refine ((hn.1.const_mul D).add ((lin_integrable z.2.1.2 (fun i => z.2.2 i j0) c).const_mul M)).mono'
    ((normalVec_cont _ _).measurable.mul (hg.comp (by fun_prop : Continuous fun w : k → ℝ => c ⬝ᵥ w).measurable)).aestronglyMeasurable
    (Filter.Eventually.of_forall fun w => ?_)
  have hn := normalVec_nonneg z.2.1.1 (fun i => z.2.2 i j0) w
  rw [norm_mul, Real.norm_of_nonneg hn, Real.norm_eq_abs]
  exact (mul_le_mul_of_nonneg_left (h _) hn).trans_eq (by simp only [Pi.add_apply]; ring)

/-- Pay forgone against full knowledge when the unknown pay is `u`, `n` episodes are left, the noise is `ρ` prior variances, and trying goes
on until the prediction falls to `-T / ρ`. -/
noncomputable def lost (T : ℝ) (n : ℕ) (ρ u : ℝ) : ℝ := if 0 ≤ u then 0 else min (T + ρ * u) (-(n * u))

variable {T ρ u : ℝ} {n : ℕ}

lemma lost_meas (T : ℝ) (n : ℕ) (ρ : ℝ) : Measurable (lost T n ρ) :=
  Measurable.ite (measurableSet_Ici (a := (0 : ℝ))) measurable_const
    (((measurable_id.const_mul ρ).const_add T).min (measurable_id.const_mul (n : ℝ)).neg)

lemma lost_le (hT : 0 ≤ T) (hρ : 0 ≤ ρ) : lost T n ρ u ≤ T + ρ * u := by
  unfold lost
  split_ifs with h
  · positivity
  · exact min_le_left _ _

lemma lost_abs (hT : 0 ≤ T) (hρ : 0 ≤ ρ) : |lost T n ρ u| ≤ T + ρ * |u| := by
  unfold lost
  split_ifs with h
  · simp; positivity
  · have hu : u < 0 := not_le.1 h
    have h1 : 0 ≤ -((n : ℝ) * u) := by nlinarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have h2 : 0 ≤ -(ρ * u) := by nlinarith
    rw [abs_of_neg hu, abs_le]
    exact ⟨le_min (by linarith) (by linarith), (min_le_left _ _).trans (by linarith)⟩

lemma lost_step : lost T (n + 1) ρ u ≤ lost T n (ρ + 1) u + (max 0 u - u) := by
  unfold lost
  split_ifs with h
  · rw [max_eq_right h]; linarith
  · rw [max_eq_left (not_le.1 h).le, ← min_add_add_right]
    push_cast
    exact min_le_min (by linarith) (by linarith)

/-- **The variance bonus keeps trying until the evidence is `t v / 2` against**, and full knowledge would have saved that. -/
theorem var_plan (h0 : x false = 0) (h1 : x true ≠ 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)) {t : ℝ} (ht : 0 ≤ t)
    (hi : ∀ n z a, index x j0 t z a ≤ index x j0 t z (h (n + 1) z)) :
    ∀ n (z : Mem S k m), (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z () ≤ n * best x j0 z -
      ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * lost (t * G.v / 2) n (G.v / var x z true) (x true ⬝ᵥ w) := by
  have hv := G.v_pos
  have hw := pay_growth (j0 := j0) hB hB0
  have hT : 0 ≤ t * G.v / 2 := by positivity
  have hs : ∀ z : Mem S k m, 0 < var x z true := fun z => form_pos z.2.1.2 h1
  have iL : ∀ (z : Mem S k m) (n : ℕ) (ρ : ℝ), 0 ≤ ρ → Integrable fun w => Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w *
      lost (t * G.v / 2) n ρ (x true ⬝ᵥ w) := fun z n ρ hρ => aff_integrable z _ (lost_meas _ n ρ) fun u => lost_abs hT hρ
  intro n
  induction n with
  | zero =>
    intro z
    have : ∫ w, Belief.normalVec z.2.1.1 (fun i => z.2.2 i j0) w * lost (t * G.v / 2) 0 (G.v / var x z true) (x true ⬝ᵥ w) ≤ 0 := by
      refine integral_nonpos fun w => mul_nonpos_of_nonneg_of_nonpos (normalVec_nonneg _ _ _) ?_
      unfold lost; split_ifs
      · exact le_rfl
      · exact (min_le_right _ _).trans (by simp)
    simp only [Env.planV, Nat.cast_zero, zero_mul]; linarith
  | succ n ih =>
    intro z
    have hP := z.2.1.2
    set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
    set ρ := G.v / var x z true with hρ
    have hρ0 : 0 < ρ := div_pos hv (hs z)
    rcases hc : h (n + 1) z with _ | _
    · -- it has stopped: the evidence against is at least `t v / 2`
      have h2 := hi n z true
      rw [hc, index, index, paid, paid, var, var, h0, zero_dotProduct, zero_dotProduct, mul_zero, add_zero] at h2
      have h3 : ∫ w, Belief.normalVec z.2.1.1 μ w * lost (t * G.v / 2) (n + 1) ρ (x true ⬝ᵥ w) ≤ t * G.v / 2 + ρ * (x true ⬝ᵥ μ) := by
        have hn := Belief.normalVec_integral hP μ
        have hl := lin_integrable' hP μ (x true)
        calc _ ≤ ∫ w, (Belief.normalVec z.2.1.1 μ w * (t * G.v / 2) + ρ * (Belief.normalVec z.2.1.1 μ w * (x true ⬝ᵥ w))) :=
              integral_mono (iL z _ _ hρ0.le) ((hn.1.mul_const _).add (hl.const_mul _)) fun w =>
                (mul_le_mul_of_nonneg_left (lost_le hT hρ0.le) (normalVec_nonneg _ _ _)).trans_eq (by ring)
          _ = _ := by rw [integral_add (hn.1.mul_const _) (hl.const_mul _), integral_mul_const, integral_const_mul, hn.2, lin_mean hP, one_mul]
      have h4 : t * G.v / 2 + ρ * (x true ⬝ᵥ μ) ≤ 0 := by
        have h5 := mul_le_mul_of_nonneg_left h2 hρ0.le
        have h6 : ρ * var x z true = G.v := div_mul_cancel₀ _ (hs z).ne'
        have h7 : ρ * (x true ⬝ᵥ μ + t / 2 * var x z true) = t * G.v / 2 + ρ * (x true ⬝ᵥ μ) := by linear_combination (t / 2) * h6
        rw [mul_zero] at h5
        exact h7.symm.trans_le h5
      have h8 := (solo_le_V hB hB0 h hh z (n + 1)).trans (V_le_best (j0 := j0) hx hB hB0 (n + 1) z)
      linarith
    · -- one more try
      have eσ : ∀ y, G.v / var x ((model G).upd z true y) true = ρ + 1 := fun y => by
        change G.v / (x true ⬝ᵥ Belief.stepP G.v (G.φ z.1 true) z.2.1.1 *ᵥ x true) = _
        rw [hx]; exact step_own hv hP (hs z)
      have hd := belief_marginal hP z.2.2 j0 (iL z n (ρ + 1) (by positivity))
      have mL : Measurable fun W : m → k → ℝ => lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ W j0) :=
        (lost_meas _ n _).comp ((by fun_prop : Continuous fun w : k → ℝ => x true ⬝ᵥ w).measurable.comp (measurable_pi_apply j0))
      have ht := tower (model G) z true (f := fun W => lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ W j0)) mL hd.1
        fun W => (Belief.lik_integral G.v_pos W).1
      have eo : ∀ y, ∫ w, Belief.normalVec ((model G).upd z true y).2.1.1 (fun i => ((model G).upd z true y).2.2 i j0) w *
          lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ w) =
          ∫ W, (model G).belief ((model G).upd z true y) W * lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ W j0) := fun y =>
        (belief_marginal ((model G).upd z true y).2.1.2 _ j0 (iL _ n (ρ + 1) (by positivity))).2.symm
      have ht2 : ∫ y, (∫ W, (model G).belief ((model G).upd z true y) W * lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ W j0)) *
          (model G).pred z true y = ∫ w, Belief.normalVec z.2.1.1 μ w * lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ w) := ht.2.trans hd.2
      have hm := mean_step (j0 := j0) hx z true n 0
      simp only [sub_zero] at hm
      have hb := solo_bound (j0 := j0) hB hB0 h hh n
      have key : ∫ w, Belief.normalVec z.2.1.1 μ w * lost (t * G.v / 2) (n + 1) ρ (x true ⬝ᵥ w) ≤
          (∫ w, Belief.normalVec z.2.1.1 μ w * lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ w)) + (best x j0 z - paid x j0 z true) := by
        have il := lag_integrable x hP μ true
        rw [← mean_lag, ← integral_add (iL z n (ρ + 1) (by positivity)) il]
        refine integral_mono (iL z (n + 1) ρ hρ0.le) ((iL z n (ρ + 1) (by positivity)).add il) fun w => ?_
        dsimp only
        rw [← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ (normalVec_nonneg _ _ _)
        rw [lag, top_two h0]; exact lost_step
      rw [solo_succ, hc]
      calc _ ≤ ∫ y, ((y j0 + n * best x j0 ((model G).upd z true y)) * (model G).pred z true y -
            (∫ W, (model G).belief ((model G).upd z true y) W * lost (t * G.v / 2) n (ρ + 1) (x true ⬝ᵥ W j0)) * (model G).pred z true y) := by
            refine integral_mono (look_integrable hw hb.1 hb.2 z true) (hm.1.sub ht.1) fun y => ?_
            dsimp only
            rw [← sub_mul]
            refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
            have h3 := ih ((model G).upd z true y)
            rw [eσ, eo] at h3
            simp only [NNReal.coe_one, one_mul]
            linarith
        _ = _ := integral_sub hm.1 ht.1
        _ ≤ _ := by rw [hm.2, ht2]; push_cast; linarith


/-- A centred Gaussian is negative half the time. -/
lemma half_neg {s : ℝ} (hs : 0 < s) : ∫ u, (Set.Iio (0 : ℝ)).indicator (fun _ => (1 : ℝ)) u ∂gaussianReal 0 s.toNNReal = 1 / 2 := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  have := nullSingletonClass_gaussianReal (μ := 0) hV0
  set γ := gaussianReal 0 s.toNNReal with hγ
  have hneg : γ.map (fun y => -y) = γ := by rw [hγ, gaussianReal_map_neg, neg_zero]
  have h1 : γ.real (Set.Iio 0) = γ.real (Set.Ioi 0) := by
    conv_lhs => rw [← hneg]
    rw [map_measureReal_apply measurable_neg measurableSet_Iio]
    congr 1; ext y; simp
  have h2 : γ.real (Set.Iio 0) + γ.real (Set.Iio 0)ᶜ = 1 := probReal_add_probReal_compl measurableSet_Iio
  have h3 : γ.real (Set.Iio 0)ᶜ = γ.real (Set.Ioi 0) := by
    rw [Set.compl_Iio, measureReal_def, measureReal_def, Ioi_ae_eq_Ici.measure_eq.symm]
  rw [integral_indicator_const _ measurableSet_Iio, smul_eq_mul, mul_one]
  linarith

/-- What stopping at `-T / ρ` forgoes when the unknown pay is centred with variance `s`: about half of `T` once `N` is large. -/
lemma lost_integral {T ρ s : ℝ} (hT : 0 ≤ T) (hρ : 0 ≤ ρ) (hs : 0 < s) {N : ℕ} (hN : 1 ≤ N) :
    T / 2 - T ^ 2 / (4 * N * √s) - ρ * √s / 2 ≤ ∫ u, lost T N ρ u ∂gaussianReal 0 s.toNNReal := by
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have hr := Real.sqrt_pos.2 hs
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  set γ := gaussianReal 0 s.toNNReal with hγ
  have hneg : γ.map (fun y => -y) = γ := by rw [hγ, gaussianReal_map_neg, neg_zero]
  have iu : Integrable (fun u : ℝ => u) γ := (memLp_id_gaussianReal 1).integrable le_rfl
  have ia : Integrable (fun u : ℝ => |u|) γ := iu.abs
  have ea : ∫ u, |u| ∂γ ≤ √s := by
    have h := (abs_moment 0 hs).2
    simp only [sub_zero, normal_eq 0 hs] at h
    rw [hγ, integral_gaussianReal_eq_integral_smul hV0]
    simpa only [smul_eq_mul, mul_comm] using h
  let g : ℝ → ℝ := fun y => if 0 < y then max 0 (T - N * y) else 0
  have mg : Measurable g := Measurable.ite (measurableSet_Ioi (a := (0 : ℝ))) (measurable_const.max (measurable_const.sub (measurable_id.const_mul _))) measurable_const
  have g0 : ∀ y, 0 ≤ g y := fun y => by simp only [g]; split_ifs; exacts [le_max_left _ _, le_rfl]
  have gT : ∀ y, g y ≤ T := fun y => by
    simp only [g]; split_ifs with h
    · exact max_le hT (by nlinarith)
    · exact hT
  have ig : Integrable (fun u => g (-u)) γ := (integrable_const T).mono' (mg.comp measurable_neg).aestronglyMeasurable
    (Filter.Eventually.of_forall fun u => by rw [Real.norm_of_nonneg (g0 _)]; exact gT _)
  have eg : ∫ u, g (-u) ∂γ ≤ T ^ 2 / (4 * N * √s) := by
    have h1 : ∫ u, g (-u) ∂γ = ∫ u, g u ∂γ := by
      conv_rhs => rw [← hneg]
      rw [integral_map measurable_neg.aemeasurable mg.aestronglyMeasurable]
    have h2 := bump_integral 0 hs (g := g) (F := fun y => T - N * y) (L := T / N) (e := 0) (D := T ^ 2 / (2 * N)) (by positivity) le_rfl g0
      (fun u hu => by simp only [g, not_lt.2 hu, ite_false]) (by fun_prop)
      (fun u hu => by
        have : N * u ≤ T := by have := (le_div_iff₀ hN').1 hu.2; linarith
        simp only [g, hu.1, ite_true]; exact max_le (by linarith) le_rfl)
      (by
        rw [intervalIntegral.integral_sub (by simp) (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const, intervalIntegral.integral_const_mul,
          integral_id, smul_eq_mul]
        apply le_of_eq; field_simp; ring)
      (fun u hu => by
        have h3 : T ≤ N * u := by have := (div_lt_iff₀ hN').1 hu; linarith
        simp only [g]; split_ifs
        · exact max_le le_rfl (by linarith)
        · exact le_rfl)
    rw [h1]; refine h2.trans (le_of_eq ?_); field_simp; ring
  have i1 : Integrable (fun u => (Set.Iio (0 : ℝ)).indicator (fun _ => (1 : ℝ)) u) γ := (integrable_const 1).indicator measurableSet_Iio
  have iL : Integrable (lost T N ρ) γ := ((integrable_const T).add (ia.const_mul ρ)).mono' (lost_meas _ _ _).aestronglyMeasurable
    (Filter.Eventually.of_forall fun u => lost_abs hT hρ)
  have jA : Integrable (fun u => T * (Set.Iio (0 : ℝ)).indicator (fun _ => (1 : ℝ)) u - g (-u)) γ := (i1.const_mul T).sub ig
  have jB : Integrable (fun u : ℝ => ρ / 2 * (u - |u|)) γ := (iu.sub ia).const_mul _
  calc T / 2 - T ^ 2 / (4 * N * √s) - ρ * √s / 2
      ≤ T * (1 / 2) - ∫ u, g (-u) ∂γ + ρ / 2 * (0 - ∫ u, |u| ∂γ) := by nlinarith [mul_le_mul_of_nonneg_left ea hρ]
    _ = ∫ u, (T * (Set.Iio (0 : ℝ)).indicator (fun _ => (1 : ℝ)) u - g (-u) + ρ / 2 * (u - |u|)) ∂γ := by
        rw [integral_add jA jB, integral_sub (i1.const_mul T) ig, integral_const_mul,
          integral_const_mul, integral_sub iu ia, half_neg hs, hγ, integral_id_gaussianReal]
    _ ≤ _ := by
        refine integral_mono (jA.add jB) iL fun u => ?_
        dsimp only
        rcases le_or_gt 0 u with h | h
        · rw [Set.indicator_of_notMem (by simpa using h), abs_of_nonneg h]
          have := g0 (-u)
          simp only [lost, h, ite_true]; linarith
        · rw [Set.indicator_of_mem (by simpa using h), abs_of_neg h]
          simp only [lost, not_le.2 h, ite_false, g, neg_pos.2 h, ite_true]
          refine le_min ?_ ?_
          · linarith [le_max_left 0 (T - N * -u)]
          · nlinarith [le_max_right 0 (T - N * -u), mul_nonneg hρ (neg_pos.2 h).le]

/-- **The variance bonus against full knowledge.** Prior: one pay known to be `0`, the other centred with variance `s`. The rule forgoes at
least `t v / 4`, less terms that vanish or stay bounded when `t` is of order `√N`. -/
theorem variance_bonus_gap (h0 : x false = 0) (h1 : x true ≠ 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)) {t : ℝ} (ht : 0 ≤ t)
    (hi : ∀ n z a, index x j0 t z a ≤ index x j0 t z (h (n + 1) z)) {z0 : Mem S k m} (hz : paid x j0 z0 true = 0) {N : ℕ} (hN : 1 ≤ N) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N h hh) ≤ N * best x j0 z0 -
      (t * G.v / 4 - (t * G.v) ^ 2 / (16 * N * √(var x z0 true)) - G.v / (2 * √(var x z0 true))) := by
  have hv := G.v_pos
  have hs : 0 < var x z0 true := form_pos z0.2.1.2 h1
  have hr := Real.sqrt_pos.2 hs
  have h2 := var_plan h0 h1 hx hB hB0 h hh ht hi N z0
  rw [lin_integral z0.2.1.2 _ _ (lost_meas _ _ _)] at h2
  have h3 := lost_integral (T := t * G.v / 2) (ρ := G.v / var x z0 true) (by positivity) (by positivity) hs hN
  have e : x true ⬝ᵥ (fun i => z0.2.2 i j0) = 0 := hz
  rw [e] at h2
  have hN' : (0 : ℝ) < N := by exact_mod_cast hN
  have e2 : G.v / var x z0 true * √(var x z0 true) / 2 = G.v / (2 * √(var x z0 true)) := by
    have := Real.sq_sqrt hs.le
    field_simp; exact this.symm ▸ rfl
  have e3 : (t * G.v / 2) ^ 2 / (4 * N * √(var x z0 true)) = (t * G.v) ^ 2 / (16 * N * √(var x z0 true)) := by field_simp; ring
  rw [return_solo hB hB0]
  rw [e2, e3] at h3
  change _ ≤ ∫ u, lost (t * G.v / 2) N (G.v / var x z0 true) u ∂gaussianReal 0 (var x z0 true).toNNReal at h3
  change _ ≤ _ - ∫ u, lost (t * G.v / 2) N (G.v / var x z0 true) u ∂gaussianReal 0 (var x z0 true).toNNReal at h2
  linarith

/-- **The variance bonus against the Bayes optimum, on one fixed prior**: at least `t v / 4` up to `log N ^ 2` and a multiple of `t ^ 2 / N`. -/
theorem variance_bonus_loses (h0 : x false = 0) (h1 : x true ≠ 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    {z0 : Mem S k m} (hz : paid x j0 z0 true = 0) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ (N : ℕ) (t : ℝ), 1 ≤ N → 0 ≤ t → ∀ (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)),
      (∀ n z a, index x j0 t z a ≤ index x j0 t z (h (n + 1) z)) →
      t * G.v / 4 - K * (t ^ 2 / N + Real.log (N + 1) ^ 2) ≤
        (model G).V (fun y => y j0) 1 N z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N h hh) := by
  obtain ⟨K, hK0, hK⟩ := V_ge_best (j0 := j0) hx hB hB0 z0
  have hv := G.v_pos
  have hs : 0 < var x z0 true := form_pos z0.2.1.2 h1
  have hr := Real.sqrt_pos.2 hs
  set q := √(var x z0 true) with hq
  refine ⟨K + G.v ^ 2 / (16 * q) + 2 * G.v / q, by positivity, fun N t hN ht h hh hi => ?_⟩
  have h2 := variance_bonus_gap h0 h1 hx hB hB0 h hh ht hi hz hN
  have h3 := hK N hN
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  set L := Real.log ((N : ℝ) + 1) with hL
  have hL2 : 1 ≤ 2 * L := log_two_ge.trans (by
    have : Real.log 2 ≤ L := Real.log_le_log two_pos (by linarith)
    linarith)
  have e1 : (t * G.v) ^ 2 / (16 * N * q) = G.v ^ 2 / (16 * q) * (t ^ 2 / N) := by field_simp
  have e2 : G.v / (2 * q) ≤ 2 * G.v / q * L ^ 2 := by
    rw [show G.v / (2 * q) = 2 * G.v / q * (1 / 4) by field_simp; norm_num]
    exact mul_le_mul_of_nonneg_left (by nlinarith) (by positivity)
  rw [← hq, e1] at h2
  have a1 : 0 ≤ t ^ 2 / N := by positivity
  have a2 : 0 ≤ L ^ 2 := by positivity
  have a3 : 0 ≤ G.v ^ 2 / (16 * q) := by positivity
  have a4 : 0 ≤ 2 * G.v / q := by positivity
  nlinarith [mul_nonneg hK0 a1, mul_nonneg a3 a2, mul_nonneg a4 a1]

/-- With a weight of order `√N`, the order that balances the worst-case bound, the loss against the Bayes optimum is at least a constant
times `√N`: `κ v / 8` for every weight `κ √N`, from some length of life on. -/
theorem variance_bonus_loses_sqrt (h0 : x false = 0) (h1 : x true ≠ 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B)
    (hB0 : 0 ≤ B) {z0 : Mem S k m} (hz : paid x j0 z0 true = 0) {κ : ℝ} (hκ : 0 < κ) :
    ∃ N0 : ℕ, ∀ N ≥ N0, ∀ (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)),
      (∀ n z a, index x j0 (κ * √N) z a ≤ index x j0 (κ * √N) z (h (n + 1) z)) →
      κ * G.v / 8 * √N ≤
        (model G).V (fun y => y j0) 1 N z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N h hh) := by
  obtain ⟨K, hK0, hK⟩ := variance_bonus_loses (j0 := j0) h0 h1 hx hB hB0 hz
  have hv := G.v_pos
  have hc : 0 < κ * G.v / 8 := by positivity
  have lim : Filter.Tendsto (fun N : ℕ => K * (κ ^ 2 + Real.log (N + 1) ^ 2) / √((N : ℝ) + 1)) Filter.atTop (nhds 0) := by
    have hX : Filter.Tendsto (fun N : ℕ => (N : ℝ) + 1) Filter.atTop Filter.atTop :=
      Filter.tendsto_atTop_add_const_right _ _ tendsto_natCast_atTop_atTop
    have l1 : Filter.Tendsto (fun y : ℝ => Real.log y ^ 2 / √y) Filter.atTop (nhds 0) := by
      have := (isLittleO_log_rpow_rpow_atTop (s := 1 / 2) 2 (by norm_num)).tendsto_div_nhds_zero
      refine this.congr fun y => ?_
      rw [Real.sqrt_eq_rpow]; norm_num
    have l2 : Filter.Tendsto (fun y : ℝ => 1 / √y) Filter.atTop (nhds 0) := by
      simp only [one_div]; exact Real.tendsto_sqrt_atTop.inv_tendsto_atTop
    have l3 := ((l2.const_mul (K * κ ^ 2)).add (l1.const_mul K)).comp hX
    simp only [mul_zero, add_zero] at l3
    refine l3.congr fun N => ?_
    simp only [Function.comp_def]; ring
  obtain ⟨N0, hN0⟩ := Filter.eventually_atTop.1 (lim.eventually (gt_mem_nhds (half_pos hc)))
  refine ⟨max N0 1, fun N hN h hh hi => ?_⟩
  have hN1 : 1 ≤ N := (le_max_right _ _).trans hN
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN1
  have h2 := hK N (κ * √N) hN1 (by positivity) h hh hi
  have e : (κ * √N) ^ 2 / N = κ ^ 2 := by rw [mul_pow, Real.sq_sqrt (by positivity)]; field_simp
  rw [e] at h2
  have h3 := hN0 N ((le_max_left _ _).trans hN)
  rw [div_lt_iff₀ (by positivity)] at h3
  have h4 : √((N : ℝ) + 1) ≤ 2 * √N := by
    rw [show (2 : ℝ) * √N = √(4 * N) by rw [Real.sqrt_mul (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by linarith)
  have h5 := mul_le_mul_of_nonneg_left h4 (half_pos hc).le
  linarith

/-! ### Bounded optimism is not enough either -/

/-- A Gaussian average is at least what an interval of width `d` near the mean gives. -/
lemma gauss_ge (μ : ℝ) {s : ℝ} (hs : 0 < s) {g : ℝ → ℝ} {a d D q : ℝ} (hd : 0 ≤ d) (hq : 0 ≤ q) (h0 : ∀ u, 0 ≤ g u)
    (hg : ∀ u ∈ Set.Ioo a (a + d), q ≤ g u) (hD : ∀ u ∈ Set.Ioo a (a + d), |u - μ| ≤ D) (hi : Integrable g (gaussianReal μ s.toNNReal)) :
    d * ((√(2 * Real.pi * s))⁻¹ * Real.exp (-D ^ 2 / (2 * s)) * q) ≤ ∫ u, g u ∂gaussianReal μ s.toNNReal := by
  have hV0 : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  rw [gaussianReal_of_var_ne_zero _ hV0, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF μ _)
    (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at hi
  simp only [toReal_gaussianPDF] at hi
  rw [integral_gaussianReal_eq_integral_smul hV0]
  have e : d * ((√(2 * Real.pi * s))⁻¹ * Real.exp (-D ^ 2 / (2 * s)) * q) =
      ∫ u, (Set.Ioo a (a + d)).indicator (fun _ => (√(2 * Real.pi * s))⁻¹ * Real.exp (-D ^ 2 / (2 * s)) * q) u := by
    rw [integral_indicator_const _ measurableSet_Ioo, Real.volume_real_Ioo_of_le (by linarith), smul_eq_mul]; ring
  rw [e]
  refine integral_mono ((integrable_indicator_iff measurableSet_Ioo).2 (integrableOn_const (by simp))) hi fun u => ?_
  by_cases hu : u ∈ Set.Ioo a (a + d)
  · rw [Set.indicator_of_mem hu]
    simp only [smul_eq_mul, gaussianPDFReal_def, Real.coe_toNNReal s hs.le]
    have h1 : (u - μ) ^ 2 ≤ D ^ 2 := by rw [← sq_abs (u - μ)]; exact pow_le_pow_left₀ (abs_nonneg _) (hD u hu) 2
    refine mul_le_mul (mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by positivity)) (hg u hu) hq (by positivity)
    exact div_le_div_of_nonneg_right (neg_le_neg h1) (by positivity)
  · rw [Set.indicator_of_notMem hu]
    exact mul_nonneg (gaussianPDFReal_nonneg _ _ _) (h0 u)

/-- One output of the prediction is Gaussian. -/
lemma pred_marginal {v : ℝ} {φ : k → ℝ} {P : Matrix k k ℝ} (hv : 0 < v) (hP : P.PosDef) (R : Matrix k m ℝ) (j : m) {F : ℝ → ℝ}
    (hF : Integrable F (gaussianReal (φ ⬝ᵥ fun i => R i j) (Belief.spread v P φ).toNNReal)) :
    Integrable (fun y : m → ℝ => F (y j) * Belief.pred v φ P R y) ∧
      ∫ y : m → ℝ, F (y j) * Belief.pred v φ P R y = ∫ u, F u ∂gaussianReal (φ ⬝ᵥ fun i => R i j) (Belief.spread v P φ).toNNReal := by
  have hs := Belief.spread_pos (φ := φ) hv hP
  have hV0 : (Belief.spread v P φ).toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  set μ := φ ⬝ᵥ fun i => R i j with hμ
  have e1 : ∀ u, F u * Belief.normal μ (Belief.spread v P φ) u = gaussianPDFReal μ (Belief.spread v P φ).toNNReal u • F u := fun u => by
    rw [normal_eq μ hs, smul_eq_mul, mul_comm]
  have i1 : Integrable fun u => F u * Belief.normal μ (Belief.spread v P φ) u := by
    simp only [e1]
    rw [gaussianReal_of_var_ne_zero _ hV0, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF μ _)
      (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at hF
    simpa only [toReal_gaussianPDF] using hF
  let f : m → ℝ → ℝ := fun l u => (if l = j then F u else 1) * Belief.normal (φ ⬝ᵥ fun i => R i l) (Belief.spread v P φ) u
  have e : ∀ y : m → ℝ, F (y j) * Belief.pred v φ P R y = ∏ l, f l (y l) := fun y => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]; rfl
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · subst h; simpa [f] using i1
    · simpa [f, h] using (Belief.normal_integral _ hs).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · rw [integral_gaussianReal_eq_integral_smul hV0]; simp only [f, ite_true]; exact integral_congr_ae (Filter.Eventually.of_forall e1)
  · intro l _ h; simpa [f, h] using (Belief.normal_integral (φ ⬝ᵥ fun i => R i l) hs).2
  · simp

lemma stepP_zero {v : ℝ} (P : Matrix k k ℝ) : Belief.stepP v 0 P = P := by
  simp [Belief.stepP, Belief.kda, Belief.gain]

lemma stepS_zero {v : ℝ} (P : Matrix k k ℝ) (R : Matrix k m ℝ) (y : m → ℝ) (j : m) : (fun i => Belief.stepS v 0 y P R i j) = fun i => R i j := by
  rw [Belief.stepS_col]; simp [Belief.gain]

/-- After one observation of the unknown behaviour its prediction moves a fraction `s / (v + s)` of the way to the outcome. -/
lemma paid_pull (hx : ∀ s a, G.φ s a = x a) (z : Mem S k m) (y : m → ℝ) :
    paid x j0 ((model G).upd z true y) true = paid x j0 z true + (y j0 - paid x j0 z true) * (var x z true / (G.v + var x z true)) := by
  change x true ⬝ᵥ (fun i => Belief.stepS G.v (G.φ z.1 true) y z.2.1.1 z.2.2 i j0) = _
  rw [hx, Belief.stepS_col, dotProduct_add, dotProduct_smul, Belief.gain, dotProduct_smul, smul_eq_mul, smul_eq_mul, Belief.spread]
  change paid x j0 z true + (y j0 - paid x j0 z true) * ((G.v + var x z true)⁻¹ * var x z true) = _
  ring

variable {bon : ℕ → ℝ → ℝ} {β : ℝ}

/-- Once the prediction is more than `β` standard deviations below `0` the unknown behaviour is never tried again. -/
lemma stopped (h0 : x false = 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)) {N : ℕ} (hb0 : ∀ n ≤ N, 0 ≤ bon n 0)
    (hb : ∀ n ≤ N, ∀ s, 0 ≤ s → bon n s ≤ β * √s)
    (hi : ∀ n < N, ∀ z a, paid x j0 z a + bon (n + 1) (var x z a) ≤ paid x j0 z (h (n + 1) z) + bon (n + 1) (var x z (h (n + 1) z))) :
    ∀ n ≤ N, ∀ z : Mem S k m, paid x j0 z true < -(β * √(var x z true)) → (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z () ≤ 0 := by
  have hw := pay_growth (j0 := j0) hB hB0
  intro n
  induction n with
  | zero => intro _ z _; exact le_rfl
  | succ n ih =>
    intro hn z hz
    have hv0 : var x z false = 0 := by rw [var, h0, zero_dotProduct]
    have hp0 : paid x j0 z false = 0 := by rw [paid, h0, zero_dotProduct]
    have hc : h (n + 1) z = false := by
      by_contra hne
      have h1 := hi n hn z false
      rw [Bool.eq_true_of_not_eq_false hne, hv0, hp0] at h1
      have h2 := hb (n + 1) hn _ (var_nonneg x z true)
      have h3 := hb0 (n + 1) hn
      linarith
    rw [solo_succ, hc]
    have hB' := solo_bound (j0 := j0) hB hB0 h hh n
    have hm := mean_step (j0 := j0) hx z false 0 0
    simp only [zero_mul, sub_zero, add_zero, hp0] at hm
    refine (integral_mono (look_integrable hw hB'.1 hB'.2 z false) hm.1 fun y => ?_).trans_eq hm.2
    refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
    have e1 : var x ((model G).upd z false y) true = var x z true := by
      change x true ⬝ᵥ Belief.stepP G.v (G.φ z.1 false) z.2.1.1 *ᵥ x true = _
      rw [hx, h0, stepP_zero]; rfl
    have e2 : paid x j0 ((model G).upd z false y) true = paid x j0 z true := by
      change x true ⬝ᵥ (fun i => Belief.stepS G.v (G.φ z.1 false) y z.2.1.1 z.2.2 i j0) = _
      rw [hx, h0, stepS_zero]; rfl
    have h3 := ih (Nat.le_of_succ_le hn) ((model G).upd z false y) (by rw [e1, e2]; exact hz)
    simp only [NNReal.coe_one, one_mul]; linarith

/-- A behaviour that looks at most `β + 1` standard deviations bad is still worth trying by this much per episode. -/
lemma best_ge (h0 : x false = 0) (h1 : x true ≠ 0) (hβ : 0 ≤ β) (z : Mem S k m) (hz0 : paid x j0 z true ≤ 0)
    (hz : -((β + 1) * √(var x z true)) ≤ paid x j0 z true) :
    √(var x z true) * ((√(2 * Real.pi * var x z true))⁻¹ * Real.exp (-(β + 3) ^ 2 / 2) * √(var x z true)) ≤ best x j0 z := by
  have hs : 0 < var x z true := form_pos z.2.1.2 h1
  have hr := Real.sqrt_pos.2 hs
  have mg : Measurable fun u : ℝ => max 0 u := measurable_const.max measurable_id
  rw [best_eq]
  simp only [top_two h0]
  rw [lin_integral z.2.1.2 _ _ mg]
  have iu : Integrable (fun u : ℝ => u) (gaussianReal (paid x j0 z true) (var x z true).toNNReal) := (memLp_id_gaussianReal 1).integrable le_rfl
  have h2 := gauss_ge (paid x j0 z true) hs (g := fun u => max 0 u) (a := √(var x z true)) (d := √(var x z true)) (D := (β + 3) * √(var x z true))
    (q := √(var x z true)) hr.le hr.le (fun u => le_max_left _ _) (fun u hu => hu.1.le.trans (le_max_right _ _))
    (fun u hu => by have := hu.1; have := hu.2; rw [abs_le]; constructor <;> nlinarith) ((integrable_const 0).sup iu)
  have e : -((β + 3) * √(var x z true)) ^ 2 / (2 * var x z true) = -(β + 3) ^ 2 / 2 := by
    rw [mul_pow, Real.sq_sqrt hs.le]; field_simp
  rw [e] at h2
  exact h2

/-- **One unlucky outcome.** Any rule whose bonus never exceeds `β` standard deviations can be put off a good behaviour by its first outcome,
and then forgoes a fixed amount per episode, `v / (2 π √(v + s)) exp (-(1 + v / s) (β + 3) ^ 2 / 2)`, for the rest of its life. -/
theorem bounded_optimism_gap (h0 : x false = 0) (h1 : x true ≠ 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B)
    (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)) (hβ : 0 ≤ β) {n : ℕ} (hb0 : ∀ l ≤ n + 1, ∀ s, 0 ≤ s → 0 ≤ bon l s)
    (hpos : ∀ s, 0 < s → 0 < bon (n + 1) s)
    (hb : ∀ l ≤ n + 1, ∀ s, 0 ≤ s → bon l s ≤ β * √s)
    (hi : ∀ l < n + 1, ∀ z a, paid x j0 z a + bon (l + 1) (var x z a) ≤ paid x j0 z (h (l + 1) z) + bon (l + 1) (var x z (h (l + 1) z)))
    {z0 : Mem S k m} (hz : paid x j0 z0 true = 0) :
    (model G).bayesReturn (fun y => y j0) 1 z0 (n + 1) ((model G).play z0 (n + 1) h hh) ≤ (n + 1) * best x j0 z0 -
      n * (G.v / (2 * Real.pi * √(G.v + var x z0 true)) * Real.exp (-((1 + G.v / var x z0 true) * ((β + 3) ^ 2 / 2)))) := by
  have hv := G.v_pos
  have hw := pay_growth (j0 := j0) hB hB0
  have hP := z0.2.1.2
  set s := var x z0 true with hs'
  have hs : 0 < s := form_pos hP h1
  have hv0 : ∀ z : Mem S k m, var x z false = 0 := fun z => by rw [var, h0, zero_dotProduct]
  have hp0 : ∀ z : Mem S k m, paid x j0 z false = 0 := fun z => by rw [paid, h0, zero_dotProduct]
  have hc : h (n + 1) z0 = true := by
    by_contra hne
    have h2 := hi n (Nat.lt_succ_self n) z0 true
    rw [Bool.eq_false_of_not_eq_true hne, hv0, hp0, hz, ← hs'] at h2
    have h3 := hpos s hs
    have h4 := hb (n + 1) le_rfl 0 le_rfl
    rw [Real.sqrt_zero, mul_zero] at h4
    linarith
  set s1 := s * G.v / (G.v + s) with hs1
  have hs1p : 0 < s1 := by positivity
  have e1 : ∀ y, var x ((model G).upd z0 true y) true = s1 := fun y => by
    change x true ⬝ᵥ Belief.stepP G.v (G.φ z0.1 true) z0.2.1.1 *ᵥ x true = _
    rw [hx, step_form hP, Belief.spread]
    change s - s ^ 2 / (G.v + s) = _
    rw [hs1]; field_simp; ring
  have e2 : ∀ y, paid x j0 ((model G).upd z0 true y) true = y j0 * (s / (G.v + s)) := fun y => by rw [paid_pull hx, hz]; ring
  set r := s / (G.v + s) with hr
  have hrp : 0 < r := by positivity
  set q := √s1 * ((√(2 * Real.pi * s1))⁻¹ * Real.exp (-(β + 3) ^ 2 / 2) * √s1) with hq
  have hq0 : 0 ≤ q := by positivity
  set d := √s1 / r with hd
  have hd0 : 0 ≤ d := by positivity
  let g : ℝ → ℝ := (Set.Ioo (-((β + 1) * d)) (-((β + 1) * d) + d)).indicator fun _ => q
  have g0 : ∀ u, 0 ≤ g u := fun u => Set.indicator_nonneg (fun _ _ => hq0) u
  have hds : r * d = √s1 := mul_div_cancel₀ _ hrp.ne'
  -- after an outcome in the interval the rule has stopped and `q` per episode is lost
  have key : ∀ y, (model G).memory.planV (fun y => y j0) 1 (solo h hh) n ((model G).upd z0 true y) () ≤
      n * best x j0 ((model G).upd z0 true y) - n * g (y j0) := fun y => by
    by_cases hu : y j0 ∈ Set.Ioo (-((β + 1) * d)) (-((β + 1) * d) + d)
    · simp only [g]
      rw [Set.indicator_of_mem hu]
      have h2 : y j0 * r < -(β * √s1) := by rw [← hds]; have := mul_lt_mul_of_pos_right hu.2 hrp; linarith
      have h3 : -((β + 1) * √s1) ≤ y j0 * r := by rw [← hds]; have := mul_lt_mul_of_pos_right hu.1 hrp; linarith
      have h4 := stopped h0 hx hB hB0 h hh (fun l hl => hb0 l hl 0 le_rfl) hb hi n (Nat.le_succ n) ((model G).upd z0 true y) (by rw [e1, e2]; exact h2)
      have h5 := best_ge (j0 := j0) h0 h1 hβ ((model G).upd z0 true y)
        (by rw [e2]; exact h2.le.trans (by have := mul_nonneg hβ (Real.sqrt_nonneg s1); linarith)) (by rw [e1, e2]; exact h3)
      rw [e1] at h5
      have := mul_le_mul_of_nonneg_left h5 (Nat.cast_nonneg (α := ℝ) n)
      linarith
    · simp only [g]
      rw [Set.indicator_of_notMem hu, mul_zero, sub_zero]
      exact (solo_le_V hB hB0 h hh _ n).trans (V_le_best (j0 := j0) hx hB hB0 n _)
  have hsp : Belief.spread G.v z0.2.1.1 (G.φ z0.1 true) = G.v + s := by rw [hx]; rfl
  have hmu : G.φ z0.1 true ⬝ᵥ (fun i => z0.2.2 i j0) = 0 := by rw [hx]; exact hz
  have ig : Integrable g (gaussianReal 0 (G.v + s).toNNReal) := (integrable_const q).indicator measurableSet_Ioo
  have hg := pred_marginal (φ := G.φ z0.1 true) hv hP z0.2.2 j0 (F := g) (by rw [hsp, hmu]; exact ig)
  rw [hsp, hmu] at hg
  have hge := gauss_ge 0 (s := G.v + s) (by positivity) (g := g) (a := -((β + 1) * d)) (d := d) (D := (β + 1) * d) (q := q) hd0 hq0 g0
    (fun u hu => by simp only [g]; rw [Set.indicator_of_mem hu])
    (fun u hu => by have h2 := hu.1; have h3 := hu.2; have := mul_nonneg hβ hd0; rw [sub_zero, abs_le]; constructor <;> nlinarith) ig
  have hm := mean_step (j0 := j0) hx z0 true n 0
  simp only [sub_zero, hz, zero_add] at hm
  have hB' := solo_bound (j0 := j0) hB hB0 h hh n
  rw [return_solo hB hB0, solo_succ, hc]
  have h6 : (model G).look (fun y => y j0) 1 (fun z => (model G).memory.planV (fun y => y j0) 1 (solo h hh) n z ()) z0 true ≤
      n * best x j0 z0 - n * ∫ u, g u ∂gaussianReal 0 (G.v + s).toNNReal := by
    rw [← hg.2, ← hm.2, ← integral_const_mul, ← integral_sub hm.1 (hg.1.const_mul _)]
    refine integral_mono (look_integrable hw hB'.1 hB'.2 z0 true) (hm.1.sub (hg.1.const_mul _)) fun y => ?_
    change _ ≤ (y j0 + n * best x j0 ((model G).upd z0 true y)) * (model G).pred z0 true y - n * (g (y j0) * (model G).pred z0 true y)
    rw [← mul_assoc, ← sub_mul]
    refine mul_le_mul_of_nonneg_right ?_ ((model G).pred_nonneg _ _ _)
    have := key y
    simp only [NNReal.coe_one, one_mul]; linarith
  have hbest : 0 ≤ best x j0 z0 := (hz.symm.le).trans (paid_le_best x j0 z0 true)
  -- the constant
  have hc2 : G.v / (2 * Real.pi * √(G.v + s)) * Real.exp (-((1 + G.v / s) * ((β + 3) ^ 2 / 2))) ≤
      d * ((√(2 * Real.pi * (G.v + s)))⁻¹ * Real.exp (-((β + 1) * d) ^ 2 / (2 * (G.v + s))) * q) := by
    have hdd : d ^ 2 = G.v * (G.v + s) / s := by
      rw [hd, div_pow, Real.sq_sqrt hs1p.le, hs1, hr]; field_simp
    have x1 : -((β + 1) * d) ^ 2 / (2 * (G.v + s)) = -(G.v / s * ((β + 1) ^ 2 / 2)) := by rw [mul_pow, hdd]; field_simp
    have x2 : Real.exp (-((1 + G.v / s) * ((β + 3) ^ 2 / 2))) ≤ Real.exp (-(G.v / s * ((β + 1) ^ 2 / 2))) * Real.exp (-(β + 3) ^ 2 / 2) := by
      rw [← Real.exp_add]
      refine Real.exp_le_exp.2 ?_
      have : G.v / s * ((β + 1) ^ 2 / 2) ≤ G.v / s * ((β + 3) ^ 2 / 2) := by gcongr; linarith
      linarith
    have x3 : d * ((√(2 * Real.pi * (G.v + s)))⁻¹ * (√s1 * ((√(2 * Real.pi * s1))⁻¹ * √s1))) = G.v / (2 * Real.pi * √(G.v + s)) := by
      have p1 := Real.pi_pos
      have a1 : √s1 ≠ 0 := (Real.sqrt_pos.2 hs1p).ne'
      have a2 : √(G.v + s) ≠ 0 := (Real.sqrt_pos.2 (by positivity)).ne'
      have a3 : √(2 * Real.pi) ≠ 0 := (Real.sqrt_pos.2 (by positivity)).ne'
      have b1 := Real.sq_sqrt hs1p.le
      have b3 := Real.sq_sqrt (show 0 ≤ 2 * Real.pi by positivity)
      have b2 : s1 / r = G.v := by rw [hs1, hr]; field_simp
      rw [Real.sqrt_mul (by positivity) (G.v + s), Real.sqrt_mul (by positivity) s1, hd]
      calc √s1 / r * ((√(2 * Real.pi) * √(G.v + s))⁻¹ * (√s1 * ((√(2 * Real.pi) * √s1)⁻¹ * √s1)))
          = (√s1 ^ 2 / r) / (√(2 * Real.pi) ^ 2 * √(G.v + s)) := by field_simp
        _ = _ := by rw [b1, b2, b3]
    rw [x1]
    calc _ ≤ G.v / (2 * Real.pi * √(G.v + s)) * (Real.exp (-(G.v / s * ((β + 1) ^ 2 / 2))) * Real.exp (-(β + 3) ^ 2 / 2)) :=
          mul_le_mul_of_nonneg_left x2 (by have := Real.pi_pos; positivity)
      _ = _ := by rw [← x3, hq]; ring
  have h7 := mul_le_mul_of_nonneg_left (hc2.trans hge) (Nat.cast_nonneg (α := ℝ) n)
  linarith

lemma log_succ_sq {M : ℝ} (hM : 2 ≤ M) : Real.log (M + 1) ^ 2 ≤ 4 * Real.log M ^ 2 := by
  have hNp : 0 < M := by linarith
  have a1 : Real.log (M + 1) ≤ 2 * Real.log M := by
    rw [← Real.log_rpow hNp, show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, Real.rpow_natCast]
    exact Real.log_le_log (by linarith) (by nlinarith)
  have a2 : 0 ≤ Real.log (M + 1) := Real.log_nonneg (by linarith)
  nlinarith

/-- A cap level of `log N / 2` leaves a chance of order `N ^ (-θ)`, `θ` just above `ρ / 2`, of giving up on a good behaviour. -/
lemma cap_exponent {ρ ε ℓ M C2 θ : ℝ} (hρ : 0 ≤ ρ) (hε0 : 0 < ε) (hℓ : 0 ≤ ℓ) (hNp : 0 < M) (hlog : ℓ ≤ Real.log M / 2 + C2)
    (hθ : θ = ρ * (1 + ε) / 2) :
    Real.exp (-(ρ * (1 + ε) * C2 + ρ * (9 * (1 + 1 / ε) / 2))) * M ^ (-θ) ≤ Real.exp (-(ρ * ((√(2 * ℓ) + 3) ^ 2 / 2))) := by
  have hsq : (√(2 * ℓ) + 3) ^ 2 / 2 ≤ (1 + ε) * ℓ + 9 * (1 + 1 / ε) / 2 := by
    have a1 := Real.sq_sqrt (show 0 ≤ 2 * ℓ by linarith)
    have a2 : 0 ≤ (ε * √(2 * ℓ) - 3) ^ 2 / ε := by positivity
    have a3 : (ε * √(2 * ℓ) - 3) ^ 2 / ε = ε * √(2 * ℓ) ^ 2 - 6 * √(2 * ℓ) + 9 * (1 / ε) := by field_simp; ring
    rw [a3, a1] at a2
    nlinarith
  rw [Real.rpow_def_of_pos hNp, ← Real.exp_add]
  refine Real.exp_le_exp.2 ?_
  have a1 := mul_le_mul_of_nonneg_left hsq (show 0 ≤ ρ by linarith)
  have a2 := mul_le_mul_of_nonneg_left hlog (show 0 ≤ ρ * (1 + ε) by positivity)
  rw [hθ]; nlinarith

/-- A power of `N` beats a smaller power and any multiple of `log N ^ 2`. -/
lemma power_beats {K θ α C4 : ℝ} (hθα : 0 < 1 - θ - α) (hθ0 : 0 < 1 - θ) (hC4p : 0 < C4) :
    ∃ N0 : ℕ, ∀ N ≥ N0, 2 ≤ N → (N : ℝ) ^ α + K * (4 * Real.log N ^ 2) < C4 * (N : ℝ) ^ (1 - θ) := by
  have lim : Filter.Tendsto (fun N : ℕ => (N : ℝ) ^ (-(1 - θ - α)) + K * (4 * (Real.log N ^ 2 / (N : ℝ) ^ (1 - θ)))) Filter.atTop (nhds 0) := by
    have l1 := (tendsto_rpow_neg_atTop hθα).comp (tendsto_natCast_atTop_atTop (R := ℝ))
    have l2 := ((isLittleO_log_rpow_rpow_atTop (s := 1 - θ) 2 hθ0).tendsto_div_nhds_zero).comp (tendsto_natCast_atTop_atTop (R := ℝ))
    have l3 := l1.add ((l2.const_mul 4).const_mul K)
    simp only [mul_zero, add_zero] at l3
    refine l3.congr fun N => ?_
    simp only [Function.comp_def]; norm_num
  obtain ⟨N0, hN0⟩ := Filter.eventually_atTop.1 (lim.eventually (gt_mem_nhds hC4p))
  refine ⟨N0, fun N hN hN2 => ?_⟩
  have hNp : (0 : ℝ) < N := by exact_mod_cast (by omega : 0 < N)
  have hfin := mul_lt_mul_of_pos_right (hN0 N hN) (Real.rpow_pos_of_pos hNp (1 - θ))
  have e1 : ((N : ℝ) ^ (-(1 - θ - α)) + K * (4 * (Real.log N ^ 2 / (N : ℝ) ^ (1 - θ)))) * (N : ℝ) ^ (1 - θ) =
      (N : ℝ) ^ α + K * (4 * Real.log N ^ 2) := by
    rw [add_mul, ← Real.rpow_add hNp, show -(1 - θ - α) + (1 - θ) = α by ring]
    congr 1
    have := (Real.rpow_pos_of_pos hNp (1 - θ)).ne'
    field_simp
  rwa [e1] at hfin

/-- **The capped rule of `BamdpSharp` loses a power of `N` on a fixed prior.** For every exponent `0 ≤ α < 1/2 - v / (2 s)`, with `s > v` the
prior variance of the unknown pay, and weights `t ≤ κ √N`, its loss against the Bayes optimum exceeds `N ^ α` from some length of life on. Wide priors bring `α` as close
to `1/2` as wished. -/
theorem capped_bonus_loses (h0 : x false = 0) (h1 : x true ≠ 0) (hx : ∀ s a, G.φ s a = x a) (hB : ∀ s a i, |G.φ s a i| ≤ B)
    (hB0 : 0 ≤ B) {z0 : Mem S k m} (hz : paid x j0 z0 true = 0) {κ b α : ℝ} (hκ : 0 ≤ κ) (hα0 : 0 ≤ α) (hα : α < 1 / 2 - G.v / (2 * var x z0 true)) :
    ∃ N0 : ℕ, ∀ N ≥ N0, ∀ t : ℝ, 0 < t → t ≤ κ * √N → ∀ (h : ℕ → Mem S k m → Bool) (hh : ∀ n, Measurable (h n)),
      (∀ n z a, paid x j0 z a + bonus Bool t b (var x z a) ≤ paid x j0 z (h (n + 1) z) + bonus Bool t b (var x z (h (n + 1) z))) →
      (N : ℝ) ^ α ≤
        (model G).V (fun y => y j0) 1 N z0 - (model G).bayesReturn (fun y => y j0) 1 z0 N ((model G).play z0 N h hh) := by
  obtain ⟨K, hK0, hK⟩ := V_ge_best (j0 := j0) hx hB hB0 z0
  have hv := G.v_pos
  set s := var x z0 true with hs'
  have hs : 0 < s := form_pos z0.2.1.2 h1
  set ρ := 1 + G.v / s with hρ
  have hρ1 : 1 < ρ := by have : 0 < G.v / s := by positivity
                         linarith
  have hα2 : ρ < 2 * (1 - α) := by
    have : G.v / (2 * s) = G.v / s / 2 := by field_simp
    rw [this] at hα; linarith
  -- room between the exponents
  set ε := (2 * (1 - α) / ρ - 1) / 2 with hε
  have hε0 : 0 < ε := by
    have : 1 < 2 * (1 - α) / ρ := (one_lt_div (by linarith)).2 hα2
    linarith
  set θ := ρ * (1 + ε) / 2 with hθ
  have hθ1 : θ < 1 - α := by
    have : θ = (ρ + 2 * (1 - α)) / 4 := by rw [hθ, hε]; field_simp; ring
    linarith
  set C2 := Real.log 2 + Real.log (1 + κ * √b) + 1 with hC2
  set C := G.v / (2 * Real.pi * √(G.v + s)) with hC
  have hCp : 0 < C := by have := Real.pi_pos; positivity
  set C4 := C * Real.exp (-(ρ * (1 + ε) * C2 + ρ * (9 * (1 + 1 / ε) / 2))) / 2 with hC4
  have hC4p : 0 < C4 := by positivity
  have hθα : 0 < 1 - θ - α := by linarith
  have hθ0 : 0 < 1 - θ := by linarith
  obtain ⟨N0, hN0⟩ := power_beats (K := K) hθα hθ0 hC4p
  refine ⟨max N0 2, fun N hN t ht htN h hh hi => ?_⟩
  have hN2 : 2 ≤ N := (le_max_right _ _).trans hN
  have hN2' : (2 : ℝ) ≤ N := by exact_mod_cast hN2
  have hNp : (0 : ℝ) < N := by linarith
  obtain ⟨n, rfl⟩ : ∃ n, N = n + 1 := ⟨N - 1, by omega⟩
  set M : ℝ := ((n + 1 : ℕ) : ℝ) with hM
  have hMn : M = n + 1 := by rw [hM]; push_cast; rfl
  set ℓ := allow Bool t b with hℓ
  have hℓ1 : 1 ≤ ℓ := allow_ge ht
  have hcard : 0 ≤ Real.log (Fintype.card Bool) / t := div_nonneg (Real.log_natCast_nonneg _) ht.le
  have hgap := bounded_optimism_gap (n := n) (bon := fun _ => bonus Bool t b) (β := √(2 * ℓ)) h0 h1 hx hB hB0 h hh (Real.sqrt_nonneg _)
    (fun _ _ y hy => le_min (by positivity) (Real.sqrt_nonneg _)) (fun y hy => lt_min (by positivity) (Real.sqrt_pos.2 (by positivity)))
    (fun _ _ y hy => (min_le_right _ _).trans_eq (Real.sqrt_mul (by positivity) y)) (fun l _ => hi l) hz
  rw [← hs', ← hρ, ← hC, ← hMn] at hgap
  have hbest := hK (n + 1) (by omega)
  rw [← hM] at hbest
  -- the exponent
  have hlog : ℓ ≤ Real.log M / 2 + C2 := by
    have a1 : 1 + t * √b ≤ (1 + κ * √b) * √M := by
      have : 1 ≤ √M := Real.one_le_sqrt.2 (by linarith)
      nlinarith [mul_le_mul_of_nonneg_right htN (Real.sqrt_nonneg b)]
    have a2 := Real.log_le_log (by positivity) a1
    rw [Real.log_mul (by positivity) (Real.sqrt_pos.2 hNp).ne', Real.log_sqrt hNp.le] at a2
    have a3 : Real.log (Fintype.card Bool) = Real.log 2 := by simp
    rw [hℓ, allow, a3, hC2]; linarith
  have hexp := cap_exponent (θ := θ) (show 0 ≤ ρ by linarith) hε0 (by linarith : 0 ≤ ℓ) hNp hlog hθ
  have hloss : C4 * M ^ (1 - θ) ≤ n * (C * Real.exp (-(ρ * ((√(2 * ℓ) + 3) ^ 2 / 2)))) := by
    have a1 : M / 2 ≤ n := by linarith
    have a2 : M ^ (1 - θ) = M * M ^ (-θ) := by rw [sub_eq_add_neg, Real.rpow_add hNp, Real.rpow_one]
    calc C4 * M ^ (1 - θ) = M / 2 * (C * (Real.exp (-(ρ * (1 + ε) * C2 + ρ * (9 * (1 + 1 / ε) / 2))) * M ^ (-θ))) := by rw [a2, hC4]; ring
      _ ≤ _ := by gcongr
  have hlast := hN0 (n + 1) ((le_max_left _ _).trans hN) hN2
  rw [← hM] at hlast
  have hlogs := mul_le_mul_of_nonneg_left (log_succ_sq hN2') hK0
  linarith

end Two

/-! ### The hypotheses can be met -/

/-- A world with the features, noise and prior variance asked for above. -/
theorem two_exists {v s : ℝ} (hv : 0 < v) (hs : 0 < s) : ∃ (G : Setup Unit Bool Unit Unit) (x : Bool → Unit → ℝ) (z0 : Mem Unit Unit Unit),
    G.v = v ∧ x false = 0 ∧ x true ≠ 0 ∧ (∀ s a, G.φ s a = x a) ∧ (∀ s a i, |G.φ s a i| ≤ 1) ∧ paid x () z0 true = 0 ∧ var x z0 true = s := by
  let x : Bool → Unit → ℝ := fun a _ => if a then 1 else 0
  refine ⟨⟨fun _ a => x a, (measurable_of_countable x).comp measurable_snd, v, hv, fun _ _ _ => (), measurable_const⟩, x,
    ((), ⟨s • 1, Matrix.PosDef.one.smul hs⟩, 0), rfl, by ext; simp [x], fun h => by simpa [x] using congrFun h (), fun _ _ => rfl,
    fun _ a _ => by cases a <;> simp [x], by simp [paid], by simp [var, x, dotProduct, Matrix.mulVec]⟩

/-- A rule that maximises predicted pay plus a bonus of the variance exists. -/
lemma rule_exists {A : Type*} [MeasurableSpace A] [Fintype A] [Nonempty A] [MeasurableSingletonClass A] (x : A → k → ℝ) (j0 : m)
    {bon : ℕ → ℝ → ℝ} (hb : ∀ n, Measurable (bon n)) : ∃ h : ℕ → Mem S k m → A, (∀ n, Measurable (h n)) ∧
      ∀ n z a, paid x j0 z a + bon (n + 1) (var x z a) ≤ paid x j0 z (h (n + 1) z) + bon (n + 1) (var x z (h (n + 1) z)) := by
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun n (z : Mem S k m) a => paid x j0 z a + bon n (var x z a)) fun n a =>
    (paid_meas a).add ((hb n).comp (var_meas a))
  exact ⟨g, hg.meas, fun n z a => hg.le (n + 1) z a⟩

end Bamdp.Gaussian

#print axioms Bamdp.Gaussian.V_ge_best
#print axioms Bamdp.Gaussian.variance_bonus_gap
#print axioms Bamdp.Gaussian.variance_bonus_loses
#print axioms Bamdp.Gaussian.variance_bonus_loses_sqrt
#print axioms Bamdp.Gaussian.bounded_optimism_gap
#print axioms Bamdp.Gaussian.capped_bonus_loses
#print axioms Bamdp.Gaussian.two_exists
#print axioms Bamdp.Gaussian.rule_exists
