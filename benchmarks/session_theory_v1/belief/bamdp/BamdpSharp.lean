import BamdpRate
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.Deriv

/-!
# A capped bonus: a wide prior costs a burn-in, not a constant factor

`BamdpRate` pays for variance at the worst rate the prior allows. Here the bonus is the smaller of the variance bonus and a multiple of the
standard deviation. Well-measured behaviours (variance below the noise) are then charged at the noise's rate, and the prior's width enters
only through a term that does not grow like the square root of the length of life.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Gaussian

section Scalar

/-- `u ≤ K log (1 + u²)` between two points where it holds, from `1` on. -/
lemma le_log_sq {K U u : ℝ} (hK : 0 ≤ K) (h1 : 1 ≤ K * Real.log 2) (hU : U ≤ K * Real.log (1 + U ^ 2)) (hu1 : 1 ≤ u) (huU : u ≤ U) :
    u ≤ K * Real.log (1 + u ^ 2) := by
  have hp : ∀ y : ℝ, 0 < 1 + y ^ 2 := fun y => by positivity
  have hd : ∀ y : ℝ, HasDerivAt (fun y => K * Real.log (1 + y ^ 2) - y) (K * (2 * y / (1 + y ^ 2)) - 1) y := fun y => by
    have h1 : HasDerivAt (fun y : ℝ => 1 + y ^ 2) (2 * y) y := by simpa using (hasDerivAt_pow 2 y).const_add 1
    exact ((h1.log (hp y).ne').const_mul K).fun_sub (hasDerivAt_id' y)
  have hc : ConcaveOn ℝ (Set.Ici 1) fun y : ℝ => K * Real.log (1 + y ^ 2) - y := by
    refine AntitoneOn.concaveOn_of_deriv (convex_Ici 1) (fun y _ => (hd y).continuousAt.continuousWithinAt)
      (fun y _ => (hd y).differentiableAt.differentiableWithinAt) fun y hy z hz hyz => ?_
    rw [interior_Ici, Set.mem_Ioi] at hy hz
    rw [(hd y).deriv, (hd z).deriv]
    have : 2 * z / (1 + z ^ 2) ≤ 2 * y / (1 + y ^ 2) := by
      rw [div_le_div_iff₀ (hp z) (hp y)]
      nlinarith [mul_nonneg (sub_nonneg.2 hyz) (sub_nonneg.2 (one_le_mul_of_one_le_of_one_le hy.le hz.le))]
    linarith [mul_le_mul_of_nonneg_left this hK]
  have h := hc.min_le_of_mem_Icc (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 (hu1.trans huU)) ⟨hu1, huU⟩
  have h2 : 0 ≤ min (K * Real.log (1 + (1 : ℝ) ^ 2) - 1) (K * Real.log (1 + U ^ 2) - U) := by
    refine le_min ?_ (by linarith)
    rw [show (1 : ℝ) + 1 ^ 2 = 2 by norm_num]; linarith
  linarith [h2.trans h]

/-- What a unit of standard deviation costs in information: the worse of its price at the noise level and at the prior's width. -/
noncomputable def price (v b : ℝ) : ℝ := max (√v / Real.log 2) (√b / Real.log (1 + b / v))

lemma price_nonneg {v b : ℝ} : 0 ≤ price v b := le_max_of_le_left (div_nonneg (Real.sqrt_nonneg _) (Real.log_nonneg one_le_two))

lemma sqrt_le_price {v b s : ℝ} (hv : 0 < v) (hs : v ≤ s) (hb : s ≤ b) : √s ≤ price v b * Real.log (1 + s / v) := by
  have hr := Real.sqrt_pos.2 hv
  have l2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have hbv : v ≤ b := hs.trans hb
  have lb : 0 < Real.log (1 + b / v) := Real.log_pos (by have : 0 < b / v := div_pos (hv.trans_le hbv) hv; linarith)
  have sq : ∀ y, v ≤ y → (√y / √v) ^ 2 = y / v := fun y hy => by rw [div_pow, Real.sq_sqrt (hv.le.trans hy), Real.sq_sqrt hv.le]
  have h := le_log_sq (K := price v b / √v) (U := √b / √v) (u := √s / √v) (div_nonneg price_nonneg hr.le) ?_ ?_ ?_ ?_
  · rw [sq s hs, div_mul_eq_mul_div] at h
    exact (div_le_div_iff_of_pos_right hr).1 h
  · have := (div_le_iff₀ l2).1 (le_max_left (√v / Real.log 2) (√b / Real.log (1 + b / v)))
    rw [div_mul_eq_mul_div, one_le_div hr]; exact this
  · have := (div_le_iff₀ lb).1 (le_max_right (√v / Real.log 2) (√b / Real.log (1 + b / v)))
    rw [sq b hbv, div_mul_eq_mul_div]; exact div_le_div_of_nonneg_right this hr.le
  · rw [one_le_div hr]; exact Real.sqrt_le_sqrt hs
  · exact div_le_div_of_nonneg_right (Real.sqrt_le_sqrt hb) hr.le

end Scalar

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m]
variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] [DecidableEq m] [Nonempty k] [Fintype A] [Nonempty A]
  [MeasurableSingletonClass A]
variable (x : A → k → ℝ) (j0 : m)

/-- The bound behind every bonus of this kind. Each behaviour may use its own tilt `τ a` and its own allowance `l a`. -/
theorem best_le_tilts (z : Mem S k m) {τ l : A → ℝ} (hτ : ∀ a, 0 < τ a) {U : ℝ}
    (hU : ∀ a, paid x j0 z a + (τ a / 2 * var x z a + l a / τ a) ≤ U) :
    best x j0 z ≤ U + ∑ a, Real.exp (-l a) / τ a := by
  set μ : k → ℝ := fun i => z.2.2 i j0 with hμ
  have hP := z.2.1.2
  let c : A → ℝ := fun a => Real.exp (-(τ a * (paid x j0 z a + τ a / 2 * var x z a)) - l a) / τ a
  have hc : ∀ a, 0 ≤ c a := fun a => div_nonneg (Real.exp_pos _).le (hτ a).le
  have pt : ∀ w, top x w ≤ U + ∑ a, c a * Real.exp (τ a * x a ⬝ᵥ w) := fun w => by
    refine ciSup_le fun a => ?_
    have h1 := Finset.single_le_sum (f := fun a => c a * Real.exp (τ a * x a ⬝ᵥ w))
      (fun a _ => mul_nonneg (hc a) (Real.exp_pos _).le) (Finset.mem_univ a)
    set u : ℝ := τ a * x a ⬝ᵥ w - τ a * (paid x j0 z a + τ a / 2 * var x z a) - l a with hu
    have h2 : c a * Real.exp (τ a * x a ⬝ᵥ w) = Real.exp u / τ a := by
      simp only [c]; rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; rw [hu]; ring
    have h3 : u / τ a ≤ Real.exp u / τ a := div_le_div_of_nonneg_right (by linarith [Real.add_one_le_exp u]) (hτ a).le
    have h4 : u / τ a = x a ⬝ᵥ w - (paid x j0 z a + (τ a / 2 * var x z a + l a / τ a)) := by
      have := (hτ a).ne'; rw [hu]; field_simp; ring
    have := hU a
    rw [h2] at h1; linarith
  have hi : ∀ a, Integrable fun w => c a * (Belief.normalVec z.2.1.1 μ w * Real.exp (τ a * x a ⬝ᵥ w)) :=
    fun a => (tilt_integral hP μ (x a) (τ a)).1.const_mul _
  have hn := Belief.normalVec_integral hP μ
  have one : ∀ a, c a * Real.exp (τ a * x a ⬝ᵥ μ + τ a ^ 2 / 2 * x a ⬝ᵥ z.2.1.1 *ᵥ x a) = Real.exp (-l a) / τ a := fun a => by
    simp only [c]
    rw [div_mul_eq_mul_div, ← Real.exp_add]
    congr 2; simp only [paid, var, hμ]; ring
  rw [best_eq]
  calc ∫ w, Belief.normalVec z.2.1.1 μ w * top x w
      ≤ ∫ w, (Belief.normalVec z.2.1.1 μ w * U + ∑ a, c a * (Belief.normalVec z.2.1.1 μ w * Real.exp (τ a * x a ⬝ᵥ w))) := by
        refine integral_mono (top_integrable x hP _) ((hn.1.mul_const _).add (integrable_finsetSum _ fun a _ => hi a)) fun w => ?_
        refine (mul_le_mul_of_nonneg_left (pt w) (normalVec_nonneg _ _ _)).trans_eq ?_
        rw [mul_add, Finset.mul_sum]
        congr 1
        exact Finset.sum_congr rfl fun a _ => by ring
    _ = U + ∑ a, Real.exp (-l a) / τ a := by
        rw [integral_add (hn.1.mul_const _) (integrable_finsetSum _ fun a _ => hi a), integral_mul_const, hn.2,
          integral_finsetSum _ fun a _ => hi a, one_mul]
        simp only [integral_const_mul, (tilt_integral hP μ (x _) (τ _)).2, one]

/-- Allowance for the standard-deviation branch. -/
noncomputable def allow (A : Type*) [Fintype A] (t b : ℝ) : ℝ := Real.log (Fintype.card A) + Real.log (1 + t * √b) + 1

/-- The capped bonus at variance `s`. -/
noncomputable def bonus (A : Type*) [Fintype A] (t b s : ℝ) : ℝ :=
  min (t / 2 * s + Real.log (Fintype.card A) / t) √(2 * allow A t b * s)

lemma allow_ge {t b : ℝ} (ht : 0 < t) : 1 ≤ allow A t b := by
  have h1 : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have h2 : 0 ≤ Real.log (1 + t * √b) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
  unfold allow; linarith

theorem best_le_capped {t b : ℝ} (ht : 0 < t) (z : Mem S k m) (hb : ∀ a, var x z a ≤ b) (hx0 : ∀ a, 0 < var x z a) {U : ℝ}
    (hU : ∀ a, paid x j0 z a + bonus A t b (var x z a) ≤ U) : best x j0 z ≤ U + 1 / t := by
  classical
  have hA : (0 : ℝ) < Fintype.card A := Nat.cast_pos.2 Fintype.card_pos
  have hl := allow_ge (A := A) (b := b) ht
  let first : A → Prop := fun a => t / 2 * var x z a + Real.log (Fintype.card A) / t ≤ √(2 * allow A t b * var x z a)
  let τ : A → ℝ := fun a => if first a then t else √(2 * allow A t b / var x z a)
  let l : A → ℝ := fun a => if first a then Real.log (Fintype.card A) else allow A t b
  have hτ : ∀ a, 0 < τ a := fun a => by
    by_cases h : first a
    · simp [τ, h, ht]
    · simp only [τ, h, ite_false]; exact Real.sqrt_pos.2 (div_pos (by linarith) (hx0 a))
  have h := best_le_tilts x j0 z hτ (l := l) (U := U) fun a => ?_
  · refine h.trans (add_le_add_right ?_ U)
    calc ∑ a, Real.exp (-l a) / τ a ≤ ∑ _a : A, (Fintype.card A : ℝ)⁻¹ / t := Finset.sum_le_sum fun a _ => ?_
      _ = 1 / t := by simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; field_simp
    by_cases h : first a
    · simp only [τ, l, h, ite_true]; rw [Real.exp_neg, Real.exp_log hA]
    · simp only [τ, l, h, ite_false]
      have hs := hx0 a
      have hq : 0 < 1 + t * √b := by positivity
      have e1 : Real.exp (-allow A t b) ≤ (Fintype.card A : ℝ)⁻¹ * (1 + t * √b)⁻¹ := by
        have h := Real.exp_le_exp.2 (show -allow A t b ≤ -Real.log (Fintype.card A) + -Real.log (1 + t * √b) by unfold allow; linarith)
        rwa [Real.exp_add, Real.exp_neg (Real.log _), Real.exp_neg (Real.log _), Real.exp_log hA, Real.exp_log hq] at h
      have e2 : 1 / √b ≤ √(2 * allow A t b / var x z a) := by
        rw [one_div, ← Real.sqrt_inv]
        refine Real.sqrt_le_sqrt ?_
        rw [inv_eq_one_div]
        exact div_le_div₀ (by linarith) (by linarith) hs (hb a)
      have hb0 : 0 < √b := Real.sqrt_pos.2 (hs.trans_le (hb a))
      calc Real.exp (-allow A t b) / √(2 * allow A t b / var x z a)
          ≤ ((Fintype.card A : ℝ)⁻¹ * (1 + t * √b)⁻¹) / (1 / √b) := div_le_div₀ (by positivity) e1 (by positivity) e2
        _ = (Fintype.card A : ℝ)⁻¹ * (√b / (1 + t * √b)) := by field_simp
        _ ≤ (Fintype.card A : ℝ)⁻¹ * (1 / t) := by
            refine mul_le_mul_of_nonneg_left ?_ (by positivity)
            rw [div_le_div_iff₀ hq ht]; linarith
        _ = _ := by ring
  · refine le_trans (add_le_add_right ?_ _) (hU a)
    by_cases h : first a
    · simp only [τ, l, h, ite_true, bonus]; exact (min_eq_left h).ge
    · simp only [τ, l, h, ite_false, bonus]
      rw [min_eq_right (not_le.1 h).le]
      have hs := hx0 a
      have hm : 0 < 2 * allow A t b := by linarith
      rw [Real.sqrt_div hm.le, Real.sqrt_mul hm.le]
      have q1 := Real.sq_sqrt hm.le; have q2 := Real.sq_sqrt hs.le
      have p1 := Real.sqrt_pos.2 hm; have p2 := Real.sqrt_pos.2 hs
      refine le_of_eq ?_
      field_simp
      rw [q1, q2]; ring

/-- The capped rule is priced, with the noise in the main term and the prior's width only in `price`. -/
lemma capped_priced {t b v : ℝ} (ht : 0 < t) (hv : 0 < v) (z : Mem S k m) (hb : ∀ a, var x z a ≤ b) (hx0 : ∀ a, 0 < var x z a) {a : A}
    (ha : ∀ a', paid x j0 z a' + bonus A t b (var x z a') ≤ paid x j0 z a + bonus A t b (var x z a)) :
    best x j0 z - paid x j0 z a ≤ (Real.log (Fintype.card A) + 1) / t
      + (t * v + √(2 * allow A t b) * price v b) * Real.log (1 + var x z a / v) := by
  have h1 := best_le_capped x j0 ht z hb hx0 ha
  have hA : 0 ≤ Real.log (Fintype.card A) := Real.log_natCast_nonneg _
  have hs := hx0 a
  have hlog : 0 ≤ Real.log (1 + var x z a / v) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
  have hp := price_nonneg (v := v) (b := b)
  have hr := Real.sqrt_nonneg (2 * allow A t b)
  have key : bonus A t b (var x z a) ≤ Real.log (Fintype.card A) / t
      + (t * v + √(2 * allow A t b) * price v b) * Real.log (1 + var x z a / v) := by
    rcases le_total (var x z a) v with h | h
    · have h2 := mul_le_mul_of_nonneg_left (var_le_log hv hs.le h) (half_pos ht).le
      have h3 := mul_nonneg (mul_nonneg hr hp) hlog
      refine (min_le_left _ _).trans ?_
      linarith
    · have h2 := mul_le_mul_of_nonneg_left (sqrt_le_price hv h (hb a)) hr
      have h3 := mul_nonneg (mul_nonneg ht.le hv.le) hlog
      have h4 := div_nonneg hA ht.le
      refine (min_le_right _ _).trans ?_
      rw [Real.sqrt_mul (by linarith [allow_ge (A := A) (b := b) ht])]
      linarith
  rw [add_div]; linarith

variable {x j0} {G : Setup S A k m} {B : ℝ} {P : Type*} [MeasurableSpace P] [Countable P] [MeasurableSingletonClass P]

lemma var_pos (hx1 : ∀ a, x a ≠ 0) (z : Mem S k m) (a : A) : 0 < var x z a := by
  simpa [var] using z.2.1.2.dotProduct_mulVec_pos (hx1 a)

/-- **Main theorem, capped bonus.** Same world, agent and competitors as `variance_bonus_near_bayes_optimal`. The loss of a life of `N`
episodes is at most `N (log |A| + 1) / t + t v R` plus a burn-in `√(2 allow) * price * R`, where `R = room` grows like `d log N`. -/
theorem capped_bonus_near_bayes_optimal [Finite P] [Nonempty P] (hx : ∀ s a, G.φ s a = x a) (hx1 : ∀ a, x a ≠ 0)
    (hB : ∀ s a i, |G.φ s a i| ≤ B) (hB0 : 0 ≤ B) {L b t : ℝ} (hL : ∀ a, x a ⬝ᵥ x a ≤ L) (hL0 : 0 ≤ L) (ht : 0 < t)
    (F : Plans P (Mem S k m) A) (p : P) (hp : ∀ n z, F.next n p z = p)
    (hi : ∀ n z a, paid x j0 z a + bonus A t b (var x z a) ≤
      paid x j0 z (F.act (n + 1) p z) + bonus A t b (var x z (F.act (n + 1) p z)))
    {g : ℕ → Mem S k m → P} (hg : IsGreedy ((model G).memory.planV (fun y => y j0) 1 F) g) {z0 : Mem S k m}
    (h0 : ∀ a, var x z0 a ≤ b) (N : ℕ) (π : Policy A (m → ℝ)) :
    (model G).bayesReturn (fun y => y j0) 1 z0 N π - (model G).bayesReturn (fun y => y j0) 1 z0 N
        ((model G).play z0 N (fun n z => F.act n (g n z) z) (Env.measurable_replan hg)) ≤
      N * ((Real.log (Fintype.card A) + 1) / t) + (t * G.v + √(2 * allow A t b) * price G.v b) * room G.v L N z0.2.1.1 := by
  have hv := G.v_pos
  refine priced_loss hx hB hB0 hL hL0 (add_nonneg (by positivity) (mul_nonneg (Real.sqrt_nonneg _) price_nonneg)) F p hp
    (fun z => ∀ a, var x z a ≤ b) (fun n z y hz a => ?_)
    (fun n z hz => capped_priced x j0 ht hv z hz (var_pos hx1 z) (hi n z)) hg h0 N π
  exact (step_form_le hv z.2.1.2 (x a)).trans (hz a)

end Bamdp.Gaussian

#print axioms Bamdp.Gaussian.sqrt_le_price
#print axioms Bamdp.Gaussian.best_le_capped
#print axioms Bamdp.Gaussian.capped_bonus_near_bayes_optimal
