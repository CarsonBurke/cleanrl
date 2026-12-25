import BamdpShare

/-!
# The factor 2 for two behaviours cannot be improved by a rule that reads only the memory

`share_ratio_card` gives a drawing rule that reads only the memory and loses at most `|A|` times what the best policy loses, so twice for two
behaviours. `two_needed`: every rule of this kind, whatever its chances, does no better than 2. For each `ε > 0` one world and one prior hold all of them above
`2 - ε`, and the world is picked before the rule. The rule knows neither the number of steps in all nor how many are left: it has to serve both 1 step and `N` steps.

The world: one behaviour pays 0 on average, which is known, and teaches nothing, so the memory stands still while it is taken and so does the rule's chance `p` of trying
the other one. The other is predicted to pay badly, and one try nearly reveals its worth. Let `δ` and `l` be the predicted losses of the two. For a
single step the rule loses `p l / δ` too much, relative to the optimum. For a long life it waits, and loses `δ / (p l)` too much. One of the two is at
least 1. An agent told in advance how long the life is escapes this.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Gaussian

/-! ### One Gaussian number -/

lemma second_moment (μ : ℝ) {s : ℝ} (hs : 0 ≤ s) :
    Integrable (fun u => (u - μ) ^ 2) (gaussianReal μ s.toNNReal) ∧ ∫ u, (u - μ) ^ 2 ∂gaussianReal μ s.toNNReal = s := by
  have hL : MemLp (fun u : ℝ => u) 2 (gaussianReal μ s.toNNReal) := memLp_id_gaussianReal 2
  refine ⟨(hL.sub (memLp_const μ)).integrable_sq, ?_⟩
  have h := variance_eq_integral (μ := gaussianReal μ s.toNNReal) (X := fun u : ℝ => u) aemeasurable_id
  rw [variance_fun_id_gaussianReal, integral_id_gaussianReal, Real.coe_toNNReal _ hs] at h
  exact h.symm

lemma gauss_pos_integrable (μ s : ℝ) : Integrable (fun u : ℝ => max 0 u) (gaussianReal μ s.toNNReal) :=
  ((integrable_const 0).sup ((memLp_id_gaussianReal 1).integrable le_rfl) : _)

lemma excess_pos (μ : ℝ) {s : ℝ} (hs : 0 < s) : 0 < excess μ s := by
  have h0 : 0 ≤ fun u : ℝ => max 0 u := fun _ => le_max_left _ _
  rw [excess, integral_pos_iff_support_of_nonneg h0 (gauss_pos_integrable μ s)]
  have hv : s.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hs).ne'
  refine lt_of_lt_of_le (pos_iff_ne_zero.2 fun h => ?_) (measure_mono (s := Set.Ioi 0) fun u hu => ?_)
  · have := gaussianReal_absolutelyContinuous' μ hv h
    simp at this
  · exact (lt_max_of_lt_right hu).ne'

/-- Far below zero little is left above it. -/
lemma excess_far {M : ℝ} (hM : 0 < M) : excess (-M) 1 ≤ 1 / (4 * M) := by
  obtain ⟨i2, e2⟩ := second_moment (-M) zero_le_one
  calc excess (-M) 1 ≤ ∫ u, (u - -M) ^ 2 * (1 / (4 * M)) ∂gaussianReal (-M) (1 : ℝ).toNNReal := by
        refine integral_mono (gauss_pos_integrable _ _) (i2.mul_const _) fun u => max_le (by positivity) ?_
        dsimp only
        rw [mul_one_div, le_div_iff₀ (by positivity)]
        nlinarith [sq_nonneg (u - M)]
    _ = _ := by rw [integral_mul_const, e2, one_mul]

lemma excess_near (μ : ℝ) {s : ℝ} (hs : 0 < s) : excess μ s ≤ max 0 μ + √s := by
  obtain ⟨i2, e2⟩ := second_moment μ hs.le
  have hq := Real.sqrt_pos.2 hs
  have hq2 := Real.mul_self_sqrt hs.le
  calc excess μ s ≤ ∫ u, ((max 0 μ + √s / 2) + (u - μ) ^ 2 * (1 / (2 * √s))) ∂gaussianReal μ s.toNNReal := by
        refine integral_mono (gauss_pos_integrable _ _) ((integrable_const _).add (i2.mul_const _)) fun u => ?_
        have h1 : u - μ ≤ √s / 2 + (u - μ) ^ 2 * (1 / (2 * √s)) := by
          have h2 : √s / 2 + (u - μ) ^ 2 * (1 / (2 * √s)) - (u - μ) = (u - μ - √s) ^ 2 * (1 / (2 * √s)) := by field_simp; ring
          have h3 : 0 ≤ (u - μ - √s) ^ 2 * (1 / (2 * √s)) := by positivity
          linarith
        have h4 : 0 ≤ (u - μ) ^ 2 * (1 / (2 * √s)) := by positivity
        exact max_le (by linarith [le_max_left 0 μ]) (by linarith [le_max_right 0 μ])
    _ = _ := by
        rw [integral_add (integrable_const _) (i2.mul_const _), integral_mul_const, e2]
        simp only [integral_const, probReal_univ, one_smul]
        have : s * (1 / (2 * √s)) = √s / 2 := by rw [mul_one_div, div_eq_div_iff (by positivity) two_ne_zero]; linear_combination -hq2 * 2
        rw [this]; ring

/-! ### The world -/

/-- Features: `false` pays nothing but noise, `true` pays the hidden number. -/
def coinX (a : Bool) (_ : Unit) : ℝ := if a then 1 else 0

def coinWorld {v : ℝ} (hv : 0 < v) : Setup Unit Bool Unit Unit where
  φ _ a := coinX a
  φ_meas := (measurable_of_countable coinX).comp measurable_snd
  v := v
  v_pos := hv
  move _ _ _ := ()
  move_meas := measurable_const

/-- The hidden number is drawn with mean `-M` and variance 1. -/
noncomputable def coinPrior (M : ℝ) : Mem Unit Unit Unit := ((), ⟨1, Matrix.PosDef.one⟩, fun _ _ => -M)

lemma coin_bound {v : ℝ} (hv : 0 < v) (s : Unit) (a : Bool) (i : Unit) : |(coinWorld hv).φ s a i| ≤ 1 := by
  cases a <;> simp [coinWorld, coinX]

variable {v : ℝ} (hv : 0 < v)

/-- Taking `false` leaves the memory as it is. -/
lemma coin_still (z : Mem Unit Unit Unit) (y : Unit → ℝ) : (model (coinWorld hv)).upd z false y = z := by
  have h0 : (coinWorld hv).φ z.1 false = 0 := by ext; simp [coinWorld, coinX]
  refine Prod.ext rfl (Prod.ext (Subtype.ext ?_) ?_)
  · change Belief.stepP _ ((coinWorld hv).φ z.1 false) z.2.1.1 = z.2.1.1
    rw [h0, Belief.stepP, Belief.kda, Belief.gain, mulVec_zero, smul_zero, zero_vecMulVec, sub_zero, Matrix.one_mul, add_zero]
  · change Belief.stepS _ ((coinWorld hv).φ z.1 false) y z.2.1.1 z.2.2 = z.2.2
    rw [h0, Belief.stepS, Belief.kda, Belief.gain, mulVec_zero, smul_zero, zero_vecMulVec, zero_vecMulVec, sub_zero, Matrix.one_mul, add_zero]

lemma coin_best (z : Mem Unit Unit Unit) : best coinX () z = excess (paid coinX () z true) (var coinX z true) := by
  have e : ∀ w : Unit → ℝ, top coinX w = max 0 (coinX true ⬝ᵥ w) := fun w => by
    refine le_antisymm (ciSup_le fun a => ?_) (max_le ?_ (le_top_of w true))
    · cases a
      · simp [coinX, dotProduct]
      · exact le_max_right _ _
    · have := le_top_of w false; simpa [coinX, dotProduct] using this
  rw [best_eq]
  simp only [e]
  exact lin_integral z.2.1.2 _ _ (measurable_const.max measurable_id)
where
  le_top_of (w : Unit → ℝ) (a : Bool) : coinX a ⬝ᵥ w ≤ top coinX w := le_ciSup (f := fun a => coinX a ⬝ᵥ w) (Set.finite_range _).bddAbove a

lemma coin_paid (z : Mem Unit Unit Unit) : paid coinX () z false = 0 := by simp [paid, coinX, dotProduct]
lemma coin_var_pos (z : Mem Unit Unit Unit) : 0 < var coinX z true :=
  form_pos z.2.1.2 fun h => by have := congrFun h (); simp [coinX] at this

/-- One try leaves at most the noise variance. -/
lemma coin_var_step (z : Mem Unit Unit Unit) (y : Unit → ℝ) : var coinX ((model (coinWorld hv)).upd z true y) true ≤ v := by
  have h := step_own (φ := coinX true) hv z.2.1.2 (coin_var_pos z)
  have h1 : 0 < var coinX ((model (coinWorld hv)).upd z true y) true := coin_var_pos _
  change v / var coinX ((model (coinWorld hv)).upd z true y) true = v / var coinX z true + 1 at h
  have h2 : 0 ≤ v / var coinX z true := div_nonneg hv.le (coin_var_pos z).le
  rw [← sub_nonneg]
  have h3 : 1 ≤ v / var coinX ((model (coinWorld hv)).upd z true y) true := by linarith
  rw [le_div_iff₀ h1] at h3
  linarith

/-! ### What a rule that only reads the memory loses -/

lemma coin_rule {p : Mem Unit Unit Unit → Bool → ℝ} (hp : Chances p) (z : Mem Unit Unit Unit) (n : ℕ) :
    ((1 - p z true) * best coinX () z + p z true * (best coinX () z - paid coinX () z true)) * n ≤
      (1 + n * p z true) * (n * best coinX () z - mixV (coinWorld hv) p () n z) := by
  have hx : ∀ s a, (coinWorld hv).φ s a = coinX a := fun _ _ => rfl
  have hB := coin_bound hv
  have p1 := hp.nonneg z true
  have ps : p z false = 1 - p z true := by have := hp.sum z; rw [Fintype.sum_bool] at this; linarith
  have p0 := hp.nonneg z false
  rw [ps] at p0
  have g0 := paid_le_best coinX () z false
  have g1 := paid_le_best coinX () z true
  rw [coin_paid] at g0
  set c := (1 - p z true) * best coinX () z + p z true * (best coinX () z - paid coinX () z true) with hc
  have hc0 : 0 ≤ c := by have := mul_nonneg p0 g0; have := mul_nonneg p1 (sub_nonneg.2 g1); positivity
  induction n with
  | zero => simp [mixV]
  | succ n ih =>
    have h := mix_step (G := coinWorld hv) (j0 := ()) hx hB zero_le_one hp n z
    rw [Fintype.sum_bool] at h
    simp only [coin_still, integral_const_mul, (model (coinWorld hv)).pred_one, mul_one, coin_paid, sub_zero, ps] at h
    have hr : 0 ≤ ∫ y : Unit → ℝ, (n * best coinX () ((model (coinWorld hv)).upd z true y) - mixV (coinWorld hv) p () n ((model (coinWorld hv)).upd z true y)) *
        (model (coinWorld hv)).pred z true y :=
      integral_nonneg fun y => mul_nonneg (sub_nonneg.2 (mixV_le_best hx hB zero_le_one hp n _)) ((model (coinWorld hv)).pred_nonneg _ _ _)
    set R := (n : ℝ) * best coinX () z - mixV (coinWorld hv) p () n z
    set R' := ((n + 1 : ℕ) : ℝ) * best coinX () z - mixV (coinWorld hv) p () (n + 1) z
    have hR : (1 - p z true) * R + c ≤ R' := by rw [h, hc]; nlinarith [mul_nonneg p1 hr]
    have hn : (0 : ℝ) ≤ n := n.cast_nonneg
    push_cast
    have q1 : 0 < 1 + (n : ℝ) * p z true := by positivity
    have q2 : c * (n + 1) ≤ (1 + n * p z true) * R' := by
      have := mul_le_mul_of_nonneg_left hR q1.le
      have := mul_le_mul_of_nonneg_left ih p0
      nlinarith
    have q3 : 0 ≤ R' := by
      by_contra hneg
      push Not at hneg
      have : 0 ≤ c * (n + 1) := by positivity
      nlinarith [mul_pos_of_neg_of_neg hneg (neg_lt_zero.2 q1)]
    nlinarith [mul_nonneg p1 q3]

/-- One try, then the better of the two: this loses the try and little more. -/
lemma coin_try (z : Mem Unit Unit Unit) (n : ℕ) :
    (n + 1 : ℕ) * best coinX () z - (model (coinWorld hv)).V (fun y => y ()) 1 (n + 1) z ≤
      (best coinX () z - paid coinX () z true) + n * √v := by
  have hr : Measurable fun y : Unit → ℝ => y () := measurable_pi_apply ()
  have hx : ∀ s a, (coinWorld hv).φ s a = coinX a := fun _ _ => rfl
  have hB := coin_bound hv
  obtain ⟨b, hb⟩ := exists_greedy (Q := fun (_ : ℕ) (z : Mem Unit Unit Unit) a => paid coinX () z a) fun _ a => paid_meas a
  have hm := best_martingale coinX () (coinWorld hv) z true
  have hpi : Integrable fun y : Unit → ℝ => (model (coinWorld hv)).pred z true y := Integrable.of_integral_ne_zero (by rw [(model _).pred_one]; exact one_ne_zero)
  have e : ∀ y : Unit → ℝ, (best coinX () ((model (coinWorld hv)).upd z true y) - √v) * (model (coinWorld hv)).pred z true y =
      best coinX () ((model (coinWorld hv)).upd z true y) * (model (coinWorld hv)).pred z true y - √v * (model (coinWorld hv)).pred z true y := fun y => sub_mul _ _ _
  have h1 := try_once (G := coinWorld hv) (j0 := ()) hx hB zero_le_one (hb.meas 0) (fun z a => hb.le 0 z a) true z n
    (f := fun y => best coinX () ((model (coinWorld hv)).upd z true y) - √v) (fun y => by
      have h2 := coin_best ((model (coinWorld hv)).upd z true y)
      have h3 := excess_near (paid coinX () ((model (coinWorld hv)).upd z true y) true) (coin_var_pos ((model (coinWorld hv)).upd z true y))
      have h4 := Real.sqrt_le_sqrt (coin_var_step hv z y)
      rcases max_choice 0 (paid coinX () ((model (coinWorld hv)).upd z true y) true) with h5 | h5
      · exact ⟨false, by rw [coin_paid]; linarith⟩
      · exact ⟨true, by linarith⟩) (by simp only [e]; exact hm.1.sub (hpi.const_mul _))
  simp only [e] at h1
  rw [integral_sub hm.1 (hpi.const_mul _), hm.2, integral_const_mul, (model _).pred_one, mul_one] at h1
  obtain ⟨g, hg⟩ := Env.exists_greedy_trySettle (E := (model (coinWorld hv)).memory) (γ := 1) (hbest := hb.meas 0) hr
  have hw := pay_growth (j0 := ()) (G := coinWorld hv) hB zero_le_one
  have h4 := Env.planV_le_ret_replan (N := n + 1) (x0 := z) (hw.envelope hr) one_pos hr (fun _ _ => ENNReal.ofReal_ne_top) hg (true, 0)
  rw [← DensityModel.bayesReturn_eq one_pos hr hw] at h4
  have h5 := h4.trans ((bayes_optimal (coinWorld hv) hB zero_le_one zero_le_one (measurable_pi_apply ()) coord_growth one_pos z (n + 1)).1.2 ⟨_, rfl⟩)
  push_cast
  linarith

/-- One step: the rule's loss, and a loss the best policy does not exceed. -/
lemma coin_one {p : Mem Unit Unit Unit → Bool → ℝ} (hp : Chances p) (z : Mem Unit Unit Unit) :
    best coinX () z - mixV (coinWorld hv) p () 1 z = (1 - p z true) * best coinX () z + p z true * (best coinX () z - paid coinX () z true) ∧
      best coinX () z - (model (coinWorld hv)).V (fun y => y ()) 1 1 z ≤ best coinX () z := by
  have hx : ∀ s a, (coinWorld hv).φ s a = coinX a := fun _ _ => rfl
  have hB := coin_bound hv
  have ps : p z false = 1 - p z true := by have := hp.sum z; rw [Fintype.sum_bool] at this; linarith
  constructor
  · have h := mix_step (G := coinWorld hv) (j0 := ()) hx hB zero_le_one hp 0 z
    rw [Fintype.sum_bool, ps] at h
    simp only [mixV, Nat.cast_zero, zero_mul, sub_zero, integral_zero, add_zero, zero_add, Nat.cast_one, one_mul, coin_paid] at h ⊢
    linarith
  · have h1 := solo_le_V (j0 := ()) (G := coinWorld hv) hB zero_le_one (fun _ _ => false) (fun _ => measurable_const) z 1
    have h2 := (planV_step (j0 := ()) (F := solo (fun _ (_ : Mem Unit Unit Unit) => false) (fun _ => measurable_const)) hx hB zero_le_one 0 z ()).2
    change _ = _ + paid coinX () z false - _ at h2
    simp only [Env.planV, Nat.cast_zero, zero_mul, sub_zero, integral_zero, zero_add, coin_paid] at h2
    simp only [Env.planV] at h1
    linarith

/-- Even the best policy loses something. -/
lemma coin_loses (z : Mem Unit Unit Unit) (hz : paid coinX () z true ≤ 0) (n : ℕ) :
    0 < (n + 1 : ℕ) * best coinX () z - (model (coinWorld hv)).V (fun y => y ()) 1 (n + 1) z := by
  have hx : ∀ s a, (coinWorld hv).φ s a = coinX a := fun _ _ => rfl
  have hB := coin_bound hv
  obtain ⟨g, hg, h⟩ := exists_opt_plan (coinWorld hv) ()
  rw [← h]
  have h1 := planV_step (j0 := ()) (F := solo g hg) hx hB zero_le_one n z ()
  have h2 := integral_nonneg (μ := volume) fun y : Unit → ℝ => mul_nonneg (sub_nonneg.2 (planV_le_best (j0 := ()) (F := solo g hg) hx hB zero_le_one n
    ((model (coinWorld hv)).upd z ((solo g hg).act (n + 1) () z) y) ((solo g hg).next n () ((model (coinWorld hv)).upd z ((solo g hg).act (n + 1) () z) y))))
    ((model (coinWorld hv)).pred_nonneg z ((solo g hg).act (n + 1) () z) y)
  have h3 := h1.2.symm.trans_ge h2
  have h4 : 0 < best coinX () z := by rw [coin_best]; exact excess_pos _ (coin_var_pos z)
  have h5 : paid coinX () z ((solo g hg).act (n + 1) () z) ≤ 0 := by
    cases (solo g hg).act (n + 1) () z
    · rw [coin_paid]
    · exact hz
  push_cast; linarith

/-- **No rule that reads only the memory beats 2.** For every `ε > 0` there are a world with two behaviours, a prior and a number of steps `N` such
that every rule choosing by chances that depend on the memory alone loses, over one step or over `N`, at least `2 - ε` times what the Bayes optimum
itself loses, which is not zero. -/
theorem two_needed {ε : ℝ} (hε : 0 < ε) : ∃ (G : Setup Unit Bool Unit Unit) (x : Bool → Unit → ℝ) (z : Mem Unit Unit Unit) (N : ℕ),
    (∀ s a, G.φ s a = x a) ∧ ∀ (p : Mem Unit Unit Unit → Bool → ℝ) (hp : Chances p), ∃ n, (n = 1 ∨ n = N) ∧
      0 < n * best x () z - (model G).V (fun y => y ()) 1 n z ∧
      (2 - ε) * (n * best x () z - (model G).V (fun y => y ()) 1 n z) ≤
        n * best x () z - (model G).bayesReturn (fun y => y ()) 1 z n (drawPlay G hp z) := by
  wlog h1 : ε ≤ 1 generalizing ε
  · obtain ⟨G, x, z, N, hx, H⟩ := this one_pos le_rfl
    refine ⟨G, x, z, N, hx, fun p hp => ?_⟩
    obtain ⟨n, hn, h0, h⟩ := H p hp
    exact ⟨n, hn, h0, (mul_le_mul_of_nonneg_right (by linarith) h0.le).trans h⟩
  set M := 1 / ε with hM
  have hM1 : 1 ≤ M := by rw [hM, le_div_iff₀ hε]; linarith
  have hMε : M * ε = 1 := by rw [hM]; field_simp
  set z := coinPrior M
  have hpd : paid coinX () z true = -M := by simp [paid, coinX, z, coinPrior, dotProduct]
  have hvr : var coinX z true = 1 := by simp [var, coinX, z, coinPrior, dotProduct]
  set δ := best coinX () z with hδ
  have hδe : δ = excess (-M) 1 := by rw [hδ, coin_best, hpd, hvr]
  have hδ0 : 0 < δ := by rw [hδe]; exact excess_pos _ one_pos
  have hδ1 : δ * (4 * M) ≤ 1 := by rw [← le_div_iff₀ (by positivity), hδe]; exact excess_far (by positivity)
  set l := δ + M with hl
  have hl0 : 0 < l := by positivity
  have hδl : δ ≤ l * (ε / 4) := by nlinarith
  obtain ⟨n, hn⟩ := exists_nat_ge (8 * l / (ε * δ))
  rw [div_le_iff₀ (by positivity)] at hn
  set v := (l * ε / (4 * (n + 1))) ^ 2 with hv'
  have hv : 0 < v := by positivity
  have hsv : n * √v ≤ l * (ε / 4) := by
    rw [hv', Real.sqrt_sq (by positivity), mul_div_assoc', div_le_iff₀ (by positivity)]
    nlinarith [mul_pos hl0 hε]
  refine ⟨coinWorld hv, coinX, z, n + 1, fun _ _ => rfl, fun p hp => ?_⟩
  have hB := coin_bound hv
  have p1 := hp.nonneg z true
  have p2 : p z true ≤ 1 := by have := hp.sum z; rw [Fintype.sum_bool] at this; linarith [hp.nonneg z false]
  have r := coin_rule hv hp z
  simp only [return_draw hB zero_le_one]
  rw [hpd, ← hδ, sub_neg_eq_add, ← hl] at r
  have pos := coin_loses hv z (by rw [hpd]; linarith)
  have try' := coin_try hv z
  rw [hpd, ← hδ, sub_neg_eq_add, ← hl] at try'
  rcases le_total δ (p z true * l) with hc | hc
  · -- tried often: too dear for a single step
    refine ⟨1, .inl rfl, pos 0, ?_⟩
    have b := coin_one hv hp z
    rw [hpd, ← hδ, sub_neg_eq_add, ← hl] at b
    rw [Nat.cast_one, one_mul, b.1]
    have b1 := mul_le_mul_of_nonneg_left b.2 (by linarith : 0 ≤ 2 - ε)
    have b2 := mul_le_mul_of_nonneg_left hδl p1
    have b3 := mul_le_mul_of_nonneg_right hc (by linarith : 0 ≤ 1 - ε / 4)
    nlinarith [mul_pos hδ0 hε]
  · -- tried seldom: too slow for a long life
    refine ⟨n + 1, .inr rfl, pos n, ?_⟩
    have a1 := try' n
    have a2 := r (n + 1)
    have a0 := pos n
    set L := ((n + 1 : ℕ) : ℝ) * δ - (model (coinWorld hv)).V (fun y => y ()) 1 (n + 1) z
    set R := ((n + 1 : ℕ) : ℝ) * δ - mixV (coinWorld hv) p () (n + 1) z
    have hpε : p z true ≤ ε / 4 := by
      have : p z true * l ≤ ε / 4 * l := by linarith
      exact le_of_mul_le_mul_right this hl0
    have a3 : L ≤ l * (1 + ε / 4) := by linarith
    have a4 : (2 - ε) * L ≤ (2 - ε / 2) * l := by nlinarith [mul_pos hl0 hε, mul_pos (mul_pos hl0 hε) hε]
    push_cast at a2
    have q1 : 0 < 1 + ((n : ℝ) + 1) * p z true := by positivity
    refine a4.trans (le_of_mul_le_mul_left (le_trans ?_ a2) q1)
    have a5 : δ * (ε / 4) ≤ (1 - p z true) * δ + p z true * l - (2 - ε / 2) * (p z true * l) := by
      nlinarith [mul_le_mul_of_nonneg_left hc (by linarith : 0 ≤ 1 - ε / 2), mul_le_mul_of_nonneg_left hpε hδ0.le]
    have a6 := mul_le_mul_of_nonneg_right a5 (by positivity : (0 : ℝ) ≤ n + 1)
    nlinarith [mul_pos hδ0 hε, mul_pos hl0 hε]

/-- **Without chances there is no bound at all.** A rule that picks one behaviour for each memory, and is not told the number of steps, loses more than any
multiple `R` of what the Bayes optimum loses, over one step or over `N`. -/
theorem fixed_choice_unbounded {R : ℝ} (hR : 1 ≤ R) : ∃ (G : Setup Unit Bool Unit Unit) (x : Bool → Unit → ℝ) (z : Mem Unit Unit Unit) (N : ℕ),
    (∀ s a, G.φ s a = x a) ∧ ∀ (h : Mem Unit Unit Unit → Bool) (hh : Measurable h), ∃ n, (n = 1 ∨ n = N) ∧
      0 < n * best x () z - (model G).V (fun y => y ()) 1 n z ∧
      R * (n * best x () z - (model G).V (fun y => y ()) 1 n z) ≤
        n * best x () z - (model G).bayesReturn (fun y => y ()) 1 z n ((model G).play z n (fun _ => h) fun _ => hh) := by
  set z := coinPrior R
  have hpd : paid coinX () z true = -R := by simp [paid, coinX, z, coinPrior, dotProduct]
  have hvr : var coinX z true = 1 := by simp [var, coinX, z, coinPrior, dotProduct]
  set δ := best coinX () z with hδ
  have hδe : δ = excess (-R) 1 := by rw [hδ, coin_best, hpd, hvr]
  have hδ0 : 0 < δ := by rw [hδe]; exact excess_pos _ one_pos
  have hδ1 : δ * (4 * R) ≤ 1 := by rw [← le_div_iff₀ (by positivity), hδe]; exact excess_far (by positivity)
  obtain ⟨n, hn⟩ := exists_nat_ge (R * (δ + R + 1) / δ)
  rw [div_le_iff₀ hδ0] at hn
  have hv : 0 < (1 / ((n : ℝ) + 1)) ^ 2 := by positivity
  have hsv : n * √((1 / ((n : ℝ) + 1)) ^ 2) ≤ 1 := by
    rw [Real.sqrt_sq (by positivity), mul_one_div, div_le_one (by positivity)]; linarith
  refine ⟨coinWorld hv, coinX, z, n + 1, fun _ _ => rfl, fun h hh => ?_⟩
  have hx : ∀ s a, (coinWorld hv).φ s a = coinX a := fun _ _ => rfl
  have hB := coin_bound hv
  have pos := coin_loses hv z (by rw [hpd]; linarith)
  simp only [return_solo hB zero_le_one]
  have st := fun j => (planV_step (j0 := ()) (F := solo (fun _ => h) fun _ => hh) hx hB zero_le_one j z ()).2
  change ∀ j, _ = _ + paid coinX () z (h z) - _ at st
  cases ha : h z
  · -- it never tries
    refine ⟨n + 1, .inr rfl, pos n, ?_⟩
    have e : ∀ j, (model (coinWorld hv)).memory.planV (fun y => y ()) 1 (solo (fun _ => h) fun _ => hh) j z () = 0 := fun j => by
      induction j with
      | zero => rfl
      | succ j ih =>
        have h1 := st j
        change ∫ y : Unit → ℝ, (j * best coinX () ((model (coinWorld hv)).upd z (h z) y) - (model (coinWorld hv)).memory.planV (fun y => y ()) 1
          (solo (fun _ => h) fun _ => hh) j ((model (coinWorld hv)).upd z (h z) y) ()) * (model (coinWorld hv)).pred z (h z) y = _ at h1
        simp only [ha, coin_still, integral_const_mul, (model (coinWorld hv)).pred_one, coin_paid, ih] at h1
        linarith
    have a1 := coin_try hv z n
    rw [hpd, ← hδ] at a1
    rw [e]
    have a2 := mul_le_mul_of_nonneg_left (a1.trans (add_le_add_right hsv _)) (by linarith : 0 ≤ R)
    refine a2.trans ?_
    push_cast; nlinarith
  · -- it tries at once
    refine ⟨1, .inl rfl, pos 0, ?_⟩
    have h1 := st 0
    simp only [Env.planV, Nat.cast_zero, zero_mul, sub_zero, integral_zero, zero_add, ha, hpd] at h1
    simp only [Env.planV, Nat.cast_one, one_mul]
    have hc : Chances fun (_ : Mem Unit Unit Unit) (a : Bool) => if a then (0 : ℝ) else 1 :=
      ⟨fun a => measurable_const, fun _ a => by split_ifs <;> simp, fun _ => by simp⟩
    have a1 := mul_le_mul_of_nonneg_left (coin_one hv hc z).2 (by linarith : 0 ≤ R)
    refine a1.trans ?_
    rw [← hδ]
    nlinarith

end Gaussian
end Bamdp
#print axioms Bamdp.Gaussian.fixed_choice_unbounded
#print axioms Bamdp.Gaussian.two_needed
