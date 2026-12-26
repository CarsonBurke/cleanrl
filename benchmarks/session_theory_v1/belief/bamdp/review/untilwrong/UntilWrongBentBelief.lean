import BamdpBentBelief

/-!
# A reading of `BamdpBentBelief`

* `within_log` closes what the file leaves open for its small model. Ways alike (mean 0, width 1) and apart, no way worth its price at first sight: any agent that asks only what is worth it loses at most `C (1 + log d)` times what any other does. `C` is one number for all `d`, `N` and prices. `small` and `large` give the numbers: `2 / min 1 (M² / d)` for any `d`, `M` the certainty loss an episode, and `3200 log d` from about 335,000 ways. Neither is meant to be tight.
* `floor_by`, `floor_line`, `floor_few`: floors for every agent at any costs, by a line of slope 0 at first sight. `best_low`: how high the best of `d` comes, from below.
* `no_factor`: `no_constant` isn't owed to a price a little too low. It stands for a rule that asks whatever is worth `1 / K` of its cost, for every `K`.
* `slope_closed`: with bounded keys and a belief with a mean size, the slope that `loss_slope` and `rest` ask for is always there.
* `trace`: for a normal belief of any rank, twice the slope is `Σ B i`, the second derivatives of the hope in the mean along the columns of `A` (`A Aᵀ` the covariance), so `tr (C H)`; and the loss is no more. Corners are allowed.

Not here: that the factor does grow as fast as `log d`; ways of unlike means or widths; what holds once some way is worth its price.
-/

set_option linter.unusedSectionVars false
universe u
open Finset MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal NNReal
namespace Bamdp
namespace BentBelief
namespace Checks
open Adapting (int_id int_abs int_sq second)

/-! ### A floor for every agent -/

section Floor
variable {ι : Type u} [Fintype ι] [DecidableEq ι] [Nontrivial ι]

lemma lint_low {α : Type*} [MeasurableSpace α] {μ : Measure α} {f : α → ℝ} (hf : Integrable f μ) : ENNReal.ofReal (∫ y, f y ∂μ) ≤ ∫⁻ y, ENNReal.ofReal (f y) ∂μ := by
  have h : ∫ y, f y ∂μ ≤ ∫ y, max (f y) 0 ∂μ := integral_mono hf hf.pos_part fun y => le_max_left _ _
  refine (ENNReal.ofReal_le_ofReal h).trans (le_of_eq ?_)
  rw [ofReal_integral_eq_lintegral_ofReal hf.pos_part (.of_forall fun _ => le_max_right _ _)]
  refine lintegral_congr fun y => ?_
  rcases le_total (f y) 0 with h | h
  · rw [max_eq_right h, ENNReal.ofReal_zero, ENNReal.ofReal_of_nonpos h]
  · rw [max_eq_left h]

lemma eval_law (m : ι → ℝ) (w : ι → ℝ≥0) (i : ι) {f : ℝ → ℝ} (hf : Integrable f (gaussianReal (m i) (w i))) :
    Integrable (fun y => f (y i)) (law m w) ∧ ∫ y, f (y i) ∂law m w = ∫ t, f t ∂gaussianReal (m i) (w i) :=
  ⟨integrable_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := f) hf, integral_comp_eval (μ := fun i => gaussianReal (m i) (w i)) (i := i) (f := f) hf.1⟩

lemma mv_add {p s : ι → ℝ≥0} (hp : ∀ i, 1 ≤ p i) : mv p s + (p + s)⁻¹ = p⁻¹ := funext fun i => by
  simp only [mv, Pi.add_apply, Pi.sub_apply, Pi.inv_apply]
  exact tsub_add_cancel_of_le (inv_anti₀ (one_pos.trans_le (hp i)) (le_add_of_nonneg_right zero_le))

/-- **A floor for any agent, by a price a way can't beat.** `g x q` is a count kept for each way, at mean `x` and known by `q`, that a telling raises by no more than `b`, in the mean, and that with `c₀` is never below the best mean. If a telling costs `θ b` for each of the `N` episodes, no agent loses less than `θ` times what the hope is above the count, each episode. -/
theorem floor_by {a : ι → ℝ} {N : ℕ} {g : ℝ → ℝ≥0 → ℝ} {b θ c₀ : ℝ} (hb : 0 ≤ b) (t0 : 0 ≤ θ) (t1 : θ ≤ 1) (ha : ∀ i, θ * b * N ≤ a i)
    (cover : ∀ (m : ι → ℝ) (p : ι → ℝ≥0), (∀ i, 1 ≤ p i) → best m ≤ c₀ + ∑ i, g (m i) (p i))
    (step : ∀ x (q s : ℝ≥0), 1 ≤ q → Integrable (fun y => g y (q + s)) (gaussianReal x (q⁻¹ - (q + s)⁻¹)) ∧ ∫ y, g y (q + s) ∂gaussianReal x (q⁻¹ - (q + s)⁻¹) ≤ g x q + b * s) :
    ∀ n ≤ N, ∀ (s : Plan ι n) (m : ι → ℝ) (p : ι → ℝ≥0), (∀ i, 1 ≤ p i) → ENNReal.ofReal (θ * n * (hope m p⁻¹ - (c₀ + ∑ i, g (m i) (p i)))) ≤ lose a n s m p := fun n => by
  induction n with
  | zero => intro _ s m p _; simp
  | succ n ih =>
    intro hn s m p hp
    change (ι → ℝ≥0) × ((ι → ℝ) → Plan ι n) at s
    obtain ⟨u, f⟩ := s
    have hp' : ∀ i, 1 ≤ (p + u) i := fun i => (hp i).trans (le_add_of_nonneg_right zero_le)
    have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    have nN : (n : ℝ) ≤ N := by exact_mod_cast (Nat.le_succ n).trans hn
    have ig := fun i => eval_law m (mv p u) i (f := fun y => g y ((p + u) i)) (step (m i) (p i) (u i) (hp i)).1
    have ih' := hope_twice m (mv p u) (p + u)⁻¹
    rw [mv_add hp] at ih'
    have iS : Integrable (fun y : ι → ℝ => ∑ i, g (y i) ((p + u) i)) (law m (mv p u)) := integrable_finsetSum _ fun i _ => (ig i).1
    have iB : Integrable (fun y : ι → ℝ => θ * n * (hope y (p + u)⁻¹ - (c₀ + ∑ i, g (y i) ((p + u) i)))) (law m (mv p u)) :=
      (ih'.1.sub ((integrable_const c₀).add iS)).const_mul _
    have vB : θ * n * (hope m p⁻¹ - (c₀ + ∑ i, g (m i) (p i))) - θ * n * (b * ∑ i, (u i : ℝ)) ≤ ∫ y, θ * n * (hope y (p + u)⁻¹ - (c₀ + ∑ i, g (y i) ((p + u) i))) ∂law m (mv p u) := by
      have iC : Integrable (fun y : ι → ℝ => c₀ + ∑ i, g (y i) ((p + u) i)) (law m (mv p u)) := (integrable_const c₀).add iS
      rw [integral_const_mul, integral_sub ih'.1 iC, integral_add (integrable_const c₀) iS, integral_finsetSum _ fun i _ => (ig i).1, ih'.2]
      have e : ∑ i, ∫ y, g (y i) ((p + u) i) ∂law m (mv p u) ≤ ∑ i, g (m i) (p i) + b * ∑ i, (u i : ℝ) := by
        rw [mul_sum, ← sum_add_distrib]; exact sum_le_sum fun i _ => (ig i).2.le.trans (step (m i) (p i) (u i) (hp i)).2
      simp only [integral_const, probReal_univ, one_smul]
      have := mul_le_mul_of_nonneg_left e (mul_nonneg t0 n0); linarith
    have cost : θ * n * (b * ∑ i, (u i : ℝ)) ≤ ∑ i, a i * u i := by
      rw [mul_sum, mul_sum]; refine sum_le_sum fun i _ => ?_
      have h1 : θ * b * n ≤ θ * b * N := mul_le_mul_of_nonneg_left nN (mul_nonneg t0 hb)
      have := mul_le_mul_of_nonneg_right (h1.trans (ha i)) (u i).2
      calc _ = θ * b * n * (u i : ℝ) := by ring
        _ ≤ _ := this
    have c1 : θ * (hope m p⁻¹ - (c₀ + ∑ i, g (m i) (p i))) ≤ cert m p⁻¹ := by
      have h1 := cert_nonneg m p⁻¹
      have h2 : hope m p⁻¹ - (c₀ + ∑ i, g (m i) (p i)) ≤ cert m p⁻¹ := by rw [cert, hope]; linarith [cover m p hp]
      exact (mul_le_mul_of_nonneg_left h2 t0).trans (mul_le_of_le_one_left h1 t1)
    change _ ≤ ENNReal.ofReal (∑ i, a i * u i + cert m p⁻¹) + ∫⁻ y, lose a n (f y) y (p + u) ∂law m (mv p u)
    refine le_trans ?_ (add_le_add le_rfl (lintegral_mono fun y => ih ((Nat.le_succ n).trans hn) (f y) y (p + u) hp'))
    refine le_trans ?_ (add_le_add le_rfl (lint_low iB))
    refine le_trans (ENNReal.ofReal_le_ofReal ?_) ENNReal.ofReal_add_le
    push_cast; linarith

lemma twice (x : ℝ) (v w : ℝ≥0) {f : ℝ → ℝ} (hf : Integrable f (gaussianReal x (v + w))) :
    Integrable (fun y => ∫ z, f z ∂gaussianReal y w) (gaussianReal x v) ∧ ∫ y, ∫ z, f z ∂gaussianReal y w ∂gaussianReal x v = ∫ z, f z ∂gaussianReal x (v + w) := by
  have cv : ((gaussianReal x v).prod (gaussianReal 0 w)).map (fun q => q.1 + q.2) = gaussianReal x (v + w) := by
    have := gaussianReal_conv_gaussianReal (m₁ := x) (m₂ := 0) (v₁ := v) (v₂ := w)
    rw [Measure.conv, add_zero] at this; exact this
  have hf0 := hf
  rw [← cv] at hf
  have mm : Measurable fun q : ℝ × ℝ => q.1 + q.2 := measurable_fst.add measurable_snd
  have i := (integrable_map_measure hf.1 mm.aemeasurable).1 hf
  -- off a null set the inner mean is over the shifted law
  have e : ∀ y, ∫ z, f z ∂gaussianReal y w = ∫ z, f (y + z) ∂gaussianReal 0 w := fun y => by
    rw [show gaussianReal y w = (gaussianReal 0 w).map (MeasurableEquiv.addLeft y) by
      rw [MeasurableEquiv.coe_addLeft, gaussianReal_map_const_add, zero_add], integral_map_equiv]; rfl
  simp_rw [e]
  refine ⟨i.integral_prod_left, ?_⟩
  rw [← cv, integral_map mm.aemeasurable hf.1]
  exact (integral_prod _ i).symm

/-- Over the line `c`, in the mean. -/
noncomputable def past (c x : ℝ) (w : ℝ≥0) : ℝ := ∫ y, max (y - c) 0 ∂gaussianReal x w

lemma int_over (c x : ℝ) (w) : Integrable (fun y => max (y - c) 0) (gaussianReal x w) := ((int_id x w).sub (integrable_const c)).pos_part

/-- The chance of a normal over `c`. -/
noncomputable def tail (c : ℝ) : ℝ := (gaussianReal 0 1).real (Set.Ioi c)
/-- Its density. -/
noncomputable def bell (c : ℝ) : ℝ := gaussianPDFReal 0 1 c

lemma bell_pos (c : ℝ) : 0 < bell c := gaussianPDFReal_pos _ _ _ one_ne_zero

lemma over_ge (c x : ℝ) (w : ℝ≥0) : (x - c) * tail c + √w * bell c ≤ past c x w := by
  have h : (gaussianReal 0 1).map (fun z => √(w : ℝ) * z + x) = gaussianReal x w := by
    rw [show (fun z => √(w : ℝ) * z + x) = (fun z => z + x) ∘ fun z => √(w : ℝ) * z from rfl, ← Measure.map_map (by fun_prop) (by fun_prop), gaussianReal_map_const_mul, gaussianReal_map_add_const]
    congr 1
    · simp
    · rw [mul_one]; ext; exact Real.sq_sqrt w.2
  rw [past, ← h, integral_map (by fun_prop) (by fun_prop)]
  have ab := above 0 c (w := 1) one_ne_zero
  have it : Integrable (fun t : ℝ => if c < t then t - 0 else 0) (gaussianReal 0 1) := by
    refine (int_id 0 1).abs.mono' (Measurable.ite measurableSet_Ioi (measurable_id.sub_const 0) measurable_const).aestronglyMeasurable (.of_forall fun t => ?_)
    by_cases ht : c < t <;> simp [ht]
  have i1 : Integrable ((Set.Ioi c).indicator fun _ => (1 : ℝ)) (gaussianReal 0 1) := (integrable_const _).indicator measurableSet_Ioi
  have e1 : ∫ t, (Set.Ioi c).indicator (fun _ => (1 : ℝ)) t ∂gaussianReal 0 1 = tail c := by rw [integral_indicator measurableSet_Ioi]; simp [tail]
  have e : (x - c) * tail c + √w * bell c = ∫ t, ((x - c) * (Set.Ioi c).indicator (fun _ => (1 : ℝ)) t + √w * (if c < t then t - 0 else 0)) ∂gaussianReal 0 1 := by
    rw [integral_add (i1.const_mul _) (it.const_mul _), integral_const_mul, integral_const_mul, e1, ab, bell]; simp
  rw [e]
  refine integral_mono ((i1.const_mul _).add (it.const_mul _)) ?_ fun t => ?_
  · have := int_over c x w
    rw [← h] at this
    exact (integrable_map_measure (f := fun z => √(w : ℝ) * z + x) (g := fun y => max (y - c) 0) (by fun_prop) (by fun_prop)).1 this
  · by_cases ht : c < t
    · simp only [Set.indicator_of_mem (show t ∈ Set.Ioi c from ht), ht, ite_true]; exact le_trans (by linarith) (le_max_left _ _)
    · simp only [Set.indicator_of_notMem (show t ∉ Set.Ioi c from ht), ht, ite_false]; simp

lemma over_one (c : ℝ) : past c 0 1 = bell c - c * tail c := by
  have ab := above 0 c (w := 1) one_ne_zero
  have it : Integrable (fun t : ℝ => if c < t then t - 0 else 0) (gaussianReal 0 1) := by
    refine (int_id 0 1).abs.mono' (Measurable.ite measurableSet_Ioi (measurable_id.sub_const 0) measurable_const).aestronglyMeasurable (.of_forall fun t => ?_)
    by_cases ht : c < t <;> simp [ht]
  have i1 : Integrable ((Set.Ioi c).indicator fun _ => (1 : ℝ)) (gaussianReal 0 1) := (integrable_const _).indicator measurableSet_Ioi
  have e1 : ∫ t, (Set.Ioi c).indicator (fun _ => (1 : ℝ)) t ∂gaussianReal 0 1 = tail c := by rw [integral_indicator measurableSet_Ioi]; simp [tail]
  have e : ∀ t, max (t - c) 0 = (if c < t then t - 0 else 0) - c * (Set.Ioi c).indicator (fun _ => (1 : ℝ)) t := fun t => by
    by_cases ht : c < t
    · simp only [Set.indicator_of_mem (show t ∈ Set.Ioi c from ht), ht, ite_true]; rw [max_eq_left (by linarith)]; ring
    · simp only [Set.indicator_of_notMem (show t ∉ Set.Ioi c from ht), ht, ite_false]; rw [max_eq_right (by linarith [not_lt.1 ht])]; ring
  simp only [past, e]
  rw [integral_sub it (i1.const_mul c), integral_const_mul, e1, ab, bell]; simp

/-- **The count kept for a way**: how far over `c` it may still come out, against a line. -/
noncomputable def kept (c x : ℝ) (q : ℝ≥0) : ℝ := 2 * (past c x q⁻¹ - past c 0 1 - tail c * x + bell c * (1 - ((q⁻¹ : ℝ≥0) : ℝ)))

lemma kept_nn (c x : ℝ) {q : ℝ≥0} (hq : 1 ≤ q) : 0 ≤ kept c x q := by
  have h := over_ge c x q⁻¹
  have w1 : ((q⁻¹ : ℝ≥0) : ℝ) ≤ 1 := by exact_mod_cast inv_le_one_of_one_le₀ hq
  have w0 : (0 : ℝ) ≤ (q⁻¹ : ℝ≥0) := (q⁻¹).2
  have r : ((q⁻¹ : ℝ≥0) : ℝ) ≤ √((q⁻¹ : ℝ≥0) : ℝ) := Real.le_sqrt_of_sq_le (by nlinarith)
  have := mul_le_mul_of_nonneg_right r (bell_pos c).le
  rw [kept, over_one]; nlinarith

lemma kept_ge {c : ℝ} (hc : tail c ≤ 1 / 2) (x : ℝ) {q : ℝ≥0} (hq : 1 ≤ q) : x ≤ c + 2 * bell c + kept c x q := by
  have b := bell_pos c
  rcases le_total x c with h | h
  · linarith [kept_nn c x hq]
  · have h1 : x - c ≤ past c x q⁻¹ := by
      have : ∫ y, (y - c) ∂gaussianReal x q⁻¹ ≤ past c x q⁻¹ := integral_mono ((int_id _ _).sub (integrable_const c)) (int_over _ _ _) fun y => le_max_left _ _
      rw [integral_sub (int_id _ _) (integrable_const c), integral_id_gaussianReal] at this; simpa using this
    have w1 : ((q⁻¹ : ℝ≥0) : ℝ) ≤ 1 := by exact_mod_cast inv_le_one_of_one_le₀ hq
    rw [kept, over_one]
    nlinarith [mul_le_mul_of_nonneg_left hc (sub_nonneg.2 h), mul_nonneg b.le (sub_nonneg.2 w1)]

lemma kept_step (c x : ℝ) (q s : ℝ≥0) (hq : 1 ≤ q) : Integrable (fun y => kept c y (q + s)) (gaussianReal x (q⁻¹ - (q + s)⁻¹)) ∧ ∫ y, kept c y (q + s) ∂gaussianReal x (q⁻¹ - (q + s)⁻¹) ≤ kept c x q + 2 * bell c * s := by
  have q0 : 0 < q := one_pos.trans_le hq
  have le : (q + s)⁻¹ ≤ q⁻¹ := inv_anti₀ q0 (le_add_of_nonneg_right zero_le)
  have t := twice x (q⁻¹ - (q + s)⁻¹) (q + s)⁻¹ (f := fun y => max (y - c) 0) (int_over _ _ _)
  rw [tsub_add_cancel_of_le le] at t
  have i1 : Integrable (fun y => past c y (q + s)⁻¹) (gaussianReal x (q⁻¹ - (q + s)⁻¹)) := t.1
  have i2 := (int_id x (q⁻¹ - (q + s)⁻¹)).const_mul (tail c)
  have i3 : Integrable (fun y => past c y (q + s)⁻¹ - past c 0 1) (gaussianReal x (q⁻¹ - (q + s)⁻¹)) := i1.sub (integrable_const (past c 0 1))
  have i5 : Integrable (fun y => past c y (q + s)⁻¹ - past c 0 1 - tail c * y) (gaussianReal x (q⁻¹ - (q + s)⁻¹)) := i3.sub i2
  have i4 := i5.add (integrable_const (bell c * (1 - (((q + s)⁻¹ : ℝ≥0) : ℝ))))
  refine ⟨i4.const_mul 2, ?_⟩
  have v : ∫ y, kept c y (q + s) ∂gaussianReal x (q⁻¹ - (q + s)⁻¹) = 2 * (past c x q⁻¹ - past c 0 1 - tail c * x + bell c * (1 - (((q + s)⁻¹ : ℝ≥0) : ℝ))) := by
    simp only [kept]
    rw [integral_const_mul, integral_add i5 (integrable_const _), integral_sub i3 i2, integral_sub i1 (integrable_const _), integral_const_mul, integral_id_gaussianReal]
    simp only [integral_const, probReal_univ, one_smul]
    rw [show ∫ y, past c y (q + s)⁻¹ ∂gaussianReal x (q⁻¹ - (q + s)⁻¹) = past c x q⁻¹ from t.2]
  rw [v, kept]
  have m := Adapting.moves_le (p := 1) (q := q) (t := s) one_pos hq
  rw [Adapting.moves, NNReal.coe_sub le] at m
  simp only [NNReal.coe_one, one_pow, div_one] at m
  nlinarith [mul_le_mul_of_nonneg_left m (bell_pos c).le]

lemma hope_zero : hope (0 : ι → ℝ) 1 = cert (0 : ι → ℝ) 1 := by
  have b : best (0 : ι → ℝ) = 0 := by obtain ⟨i, h⟩ := best_is (0 : ι → ℝ); exact h
  rw [cert, b, sub_zero, hope]

/-- **No agent does better than this**, on any ways alike at 0 and 1 wide: if a telling of any way costs `2 θ bell c` an episode, it loses `θ (M - c - 2 bell c)` an episode, `M` the certainty loss at the start. For any line `c`. -/
theorem floor_line {a : ι → ℝ} {N : ℕ} {c θ : ℝ} (hc : tail c ≤ 1 / 2) (t0 : 0 ≤ θ) (t1 : θ ≤ 1) (ha : ∀ i, θ * (2 * bell c) * N ≤ a i) (s : Plan ι N) :
    ENNReal.ofReal (θ * N * (cert (0 : ι → ℝ) 1 - (c + 2 * bell c))) ≤ lose a N s 0 1 := by
  have h := floor_by (g := kept c) (c₀ := c + 2 * bell c) (by linarith [bell_pos c]) t0 t1 ha (fun m p hp => ?_) (kept_step c) N le_rfl s 0 1 fun _ => le_rfl
  · have k : kept c 0 1 = 0 := by simp [kept]
    simp only [Pi.zero_apply, Pi.one_apply, k, sum_const_zero, add_zero, inv_one, hope_zero] at h; exact h
  · obtain ⟨j, hj⟩ := best_is m
    rw [hj]; refine (kept_ge hc (m j) (hp j)).trans (add_le_add le_rfl ?_)
    exact single_le_sum (f := fun i => kept c (m i) (p i)) (fun i _ => kept_nn c (m i) (hp i)) (mem_univ j)

/-- The same by squares, good for few ways. -/
theorem floor_few {a : ι → ℝ} {N : ℕ} {e θ : ℝ} (he : 0 < e) (t0 : 0 ≤ θ) (t1 : θ ≤ 1) (ha : ∀ i, θ * (1 / (2 * e)) * N ≤ a i) (s : Plan ι N) :
    ENNReal.ofReal (θ * N * (cert (0 : ι → ℝ) 1 - e / 2)) ≤ lose a N s 0 1 := by
  have h := floor_by (g := fun x _ => 1 / (2 * e) * x ^ 2) (c₀ := e / 2) (by positivity) t0 t1 ha (fun m p hp => ?_) (fun x (q r : ℝ≥0) hq => ⟨(int_sq _ _).const_mul _, ?_⟩) N le_rfl s 0 1 fun _ => le_rfl
  · simpa [hope_zero] using h
  · obtain ⟨j, hj⟩ := best_is m
    rw [hj]; refine le_trans ?_ (add_le_add le_rfl (single_le_sum (f := fun i => 1 / (2 * e) * (m i) ^ 2) (fun i _ => by positivity) (mem_univ j)))
    have : m j = e / 2 + 1 / (2 * e) * (m j) ^ 2 - 1 / (2 * e) * (m j - e) ^ 2 := by field_simp; ring
    have := (show 0 ≤ 1 / (2 * e) * (m j - e) ^ 2 by positivity); linarith
  · have le : (q + r)⁻¹ ≤ q⁻¹ := inv_anti₀ (one_pos.trans_le hq) (le_add_of_nonneg_right zero_le)
    have m := Adapting.moves_le (p := 1) (q := q) (t := r) one_pos hq
    rw [Adapting.moves] at m
    simp only [NNReal.coe_one, one_pow, div_one] at m
    rw [integral_const_mul, second, mul_add]
    exact add_le_add le_rfl (mul_le_mul_of_nonneg_left m (by positivity))
/-! ### How high the best of many comes, from below -/

lemma bell_eq (x : ℝ) : bell x = (√(2 * Real.pi))⁻¹ * Real.exp (-(x ^ 2 / 2)) := by rw [bell, gaussianPDFReal_def]; simp [neg_div]

lemma bell_shift (x y : ℝ) : bell x = bell y * Real.exp ((y ^ 2 - x ^ 2) / 2) := by
  rw [bell_eq, bell_eq, mul_assoc, ← Real.exp_add]; congr 2; ring

lemma bell_le (x : ℝ) : bell x ≤ Real.exp (-(x ^ 2 / 2)) / 2 := by
  have h2 : (2 : ℝ) ≤ √(2 * Real.pi) := Real.le_sqrt_of_sq_le (by nlinarith [Real.pi_gt_three])
  rw [bell_eq, div_eq_inv_mul (Real.exp _)]; exact mul_le_mul_of_nonneg_right (inv_anti₀ two_pos h2) (Real.exp_pos _).le

lemma tail_sharp {x : ℝ} (hx : 0 ≤ x) : ENNReal.ofReal (bell x * Real.exp (-(3 / 2)) / (1 + x)) ≤ gaussianReal 0 1 (Set.Ici x) := by
  have x1 : 0 < 1 + x := by linarith
  set c := bell x * Real.exp (-(3 / 2)) with hc
  have c0 : 0 ≤ c := mul_nonneg (bell_pos x).le (Real.exp_pos _).le
  rw [gaussianReal_apply 0 one_ne_zero]
  calc _ = ∫⁻ _ in Set.Icc x (x + 1 / (1 + x)), ENNReal.ofReal c := by rw [setLIntegral_const, Real.volume_Icc, ← ENNReal.ofReal_mul c0]; congr 1; ring
    _ ≤ ∫⁻ y in Set.Icc x (x + 1 / (1 + x)), gaussianPDF 0 1 y := setLIntegral_mono (measurable_gaussianPDF 0 1) fun y hy => ENNReal.ofReal_le_ofReal (by
        change c ≤ bell y
        rw [bell_shift y x, hc]
        refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (bell_pos x).le
        have d0 : 0 ≤ 1 / (1 + x) := by positivity
        have d1 : 1 / (1 + x) ≤ 1 := by rw [div_le_one x1]; linarith
        have d2 : x * (1 / (1 + x)) ≤ 1 := by rw [mul_one_div, div_le_one x1]; linarith
        have : y ^ 2 ≤ (x + 1 / (1 + x)) ^ 2 := pow_le_pow_left₀ (hx.trans hy.1) hy.2 2
        nlinarith)
    _ ≤ _ := lintegral_mono_set fun y hy => hy.1

lemma low_chance {x Q : ℝ} (hQ : ENNReal.ofReal Q ≤ gaussianReal 0 1 (Set.Ici x)) (Q0 : 0 ≤ Q) : law (0 : ι → ℝ) 1 {y | best y < x} ≤ ENNReal.ofReal (Real.exp (-(Fintype.card ι * Q))) := by
  have e : {y : ι → ℝ | best y < x} = Set.univ.pi fun _ => Set.Iio x := by
    ext y; simp only [Set.mem_ofPred_eq, Set.mem_univ_pi, Set.mem_Iio, best, sup'_lt_iff, mem_univ, true_implies]
  rw [e, law, Measure.pi_pi]
  simp only [Pi.zero_apply, Pi.one_apply, prod_const, card_univ]
  have h1 : gaussianReal 0 1 (Set.Iio x) ≤ ENNReal.ofReal (Real.exp (-Q)) := by
    rw [← Set.compl_Ici, prob_compl_eq_one_sub measurableSet_Ici]
    refine (tsub_le_tsub_left hQ 1).trans ?_
    rw [← ENNReal.ofReal_one, ← ENNReal.ofReal_sub _ Q0]
    exact ENNReal.ofReal_le_ofReal (by linarith [Real.add_one_le_exp (-Q)])
  refine (pow_le_pow_left₀ zero_le h1 _).trans (le_of_eq ?_)
  rw [← ENNReal.ofReal_pow (Real.exp_pos _).le, ← Real.exp_natCast_mul]; congr 2; ring

lemma e_low : (2.7 : ℝ) ≤ Real.exp 1 := by
  refine le_trans ?_ (Real.sum_le_exp_of_nonneg zero_le_one 5)
  norm_num [Finset.sum_range_succ, Nat.factorial]

lemma e_up : Real.exp 1 ≤ 2.72 := by
  refine (Real.exp_bound' zero_le_one le_rfl (n := 5) (by norm_num)).trans ?_
  norm_num [Finset.sum_range_succ, Nat.factorial]

lemma e2 : Real.exp (-2) ≤ 0.14 := by
  have h := e_low
  rw [Real.exp_neg, show (2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]
  rw [inv_le_comm₀ (by positivity) (by norm_num)]; nlinarith

/-- **The best of `d` comes this high in the mean**: `k` with `d` times the density at `k` about `9 (1 + k)`. -/
theorem best_low {k : ℝ} (k4 : 4 ≤ k) (hk : Fintype.card ι * bell k = 2 * Real.exp (3 / 2) * (1 + k)) : k - 1 / (4 * k) ≤ cert (0 : ι → ℝ) 1 := by
  have k0 : 0 < k := by linarith
  have ch : ∀ t, 0 ≤ t → t ≤ k → law (0 : ι → ℝ) 1 {y | best y < k - t} ≤ ENNReal.ofReal (Real.exp (-2) * Real.exp (-k * t)) := fun t t0 t1 => by
    have x0 : 0 ≤ k - t := by linarith
    have b0 := bell_pos (k - t)
    refine (low_chance (tail_sharp x0) (by positivity)).trans (ENNReal.ofReal_le_ofReal ?_)
    rw [← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    have h1 : 1 + k * t / 2 ≤ Real.exp ((k ^ 2 - (k - t) ^ 2) / 2) := (by nlinarith : 1 + k * t / 2 ≤ (k ^ 2 - (k - t) ^ 2) / 2 + 1).trans (Real.add_one_le_exp _)
    have h2 : Real.exp (3 / 2) * Real.exp (-(3 / 2)) = 1 := by rw [← Real.exp_add]; simp
    have h3 : (Fintype.card ι : ℝ) * (bell (k - t) * Real.exp (-(3 / 2)) / (1 + (k - t))) = 2 * ((1 + k) / (1 + (k - t))) * Real.exp ((k ^ 2 - (k - t) ^ 2) / 2) := by
      rw [bell_shift (k - t) k]
      calc _ = (Fintype.card ι * bell k) * Real.exp (-(3 / 2)) * Real.exp ((k ^ 2 - (k - t) ^ 2) / 2) / (1 + (k - t)) := by ring
        _ = (Real.exp (3 / 2) * Real.exp (-(3 / 2))) * (2 * (1 + k)) * Real.exp ((k ^ 2 - (k - t) ^ 2) / 2) / (1 + (k - t)) := by rw [hk]; ring
        _ = _ := by rw [h2]; ring
    have h4 : 1 ≤ (1 + k) / (1 + (k - t)) := by rw [one_le_div (by linarith)]; linarith
    have h5 : 1 + k * t / 2 ≤ (1 + k) / (1 + (k - t)) * Real.exp ((k ^ 2 - (k - t) ^ 2) / 2) := h1.trans (le_mul_of_one_le_left (Real.exp_pos _).le h4)
    rw [h3]; linarith
  set μ := law (0 : ι → ℝ) 1 with hμ
  set F : (ι → ℝ) → ℝ := fun y => max (k - max (best y) 0) 0 with hF
  have ib : Integrable best μ := int_best _ _
  have iF : Integrable F μ := ((integrable_const k).sub ib.pos_part).pos_part
  have vF : ∫ y, F y ∂μ ≤ 0.14 / k := by
    have h1 : ENNReal.ofReal (∫ y, F y ∂μ) ≤ ENNReal.ofReal (Real.exp (-2) / k) := by
      have F0 : 0 ≤ᵐ[μ] F := .of_forall fun y => le_max_right _ _
      rw [ofReal_integral_eq_lintegral_ofReal iF F0, lintegral_eq_lintegral_meas_lt μ F0 iF.1.aemeasurable]
      have ie : IntegrableOn (fun t : ℝ => Real.exp (-2) * Real.exp (-k * t)) (Set.Ioi 0) := (integrableOn_exp_mul_Ioi (by linarith) 0).const_mul _
      have ve : ∫ t in Set.Ioi (0 : ℝ), Real.exp (-2) * Real.exp (-k * t) = Real.exp (-2) / k := by
        rw [integral_const_mul, integral_exp_mul_Ioi (by linarith) 0]; simp [neg_div_neg_eq]; ring
      rw [← ve, ofReal_integral_eq_lintegral_ofReal ie (.of_forall fun _ => by positivity)]
      refine setLIntegral_mono (by fun_prop) fun t (ht : 0 < t) => ?_
      rcases le_total t k with h | h
      · refine (measure_mono (show {y | t < F y} ⊆ {y : ι → ℝ | best y < k - t} from fun y (hy : t < F y) => ?_)).trans (ch t ht.le h)
        have : t < k - max (best y) 0 := by
          rcases lt_max_iff.1 hy with h | h
          · exact h
          · linarith
        change best y < k - t
        have := le_max_left (best y) 0; linarith
      · have : {y | t < F y} = ∅ := Set.eq_empty_of_forall_notMem fun y (hy : t < F y) => by
          have : F y ≤ k := max_le (by linarith [le_max_right (best y) 0]) k0.le
          linarith
        rw [this, measure_empty]; exact zero_le
    have h2 := (ENNReal.ofReal_le_ofReal_iff (by positivity)).1 h1
    exact h2.trans (div_le_div_of_nonneg_right e2 k0.le)
  obtain ⟨i₀⟩ : Nonempty ι := inferInstance
  set e := 1 / (8 * k) with he
  have e0 : 0 < e := by positivity
  have mA : MeasurableSet {y : ι → ℝ | best y < 0} := measurableSet_lt best_meas measurable_const
  have sq := eval_law (0 : ι → ℝ) 1 i₀ (f := fun x => x ^ 2) (int_sq _ _)
  have sv : ∫ y : ι → ℝ, (y i₀) ^ 2 ∂μ = 1 := by rw [hμ, sq.2, second]; simp
  have iA : Integrable ({y : ι → ℝ | best y < 0}.indicator fun _ => (1 : ℝ)) μ := (integrable_const _).indicator mA
  have vA : ∫ y, {y : ι → ℝ | best y < 0}.indicator (fun _ => (1 : ℝ)) y ∂μ ≤ 0.14 * (64 / k ^ 8) := by
    rw [integral_indicator mA]; simp only [integral_const, smul_eq_mul, mul_one, measureReal_restrict_apply_univ]
    have h1 := ch k k0.le le_rfl
    rw [sub_self] at h1
    have h2 : μ.real {y | best y < 0} ≤ Real.exp (-2) * Real.exp (-k * k) := ENNReal.toReal_le_of_le_ofReal (by positivity) h1
    refine h2.trans (mul_le_mul e2 ?_ (Real.exp_pos _).le (by norm_num))
    have q := Real.quadratic_le_exp_of_nonneg (show 0 ≤ k ^ 2 / 2 by positivity)
    have q2 : k ^ 4 / 8 ≤ Real.exp (k ^ 2 / 2) := by nlinarith [sq_nonneg k]
    have q3 : (k ^ 4 / 8) ^ 2 ≤ Real.exp (k ^ 2 / 2) ^ 2 := pow_le_pow_left₀ (by positivity) q2 2
    have q4 : Real.exp (k ^ 2 / 2) ^ 2 = Real.exp (k * k) := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
    rw [neg_mul, Real.exp_neg, show 64 / k ^ 8 = ((k ^ 4 / 8) ^ 2)⁻¹ by field_simp; norm_num]
    exact inv_anti₀ (by positivity) (q3.trans q4.le)
  have main : ∫ y, (k - F y - (e / 2 * (y i₀) ^ 2 + 1 / (2 * e) * {y : ι → ℝ | best y < 0}.indicator (fun _ => (1 : ℝ)) y)) ∂μ ≤ ∫ y, best y ∂μ := by
    refine integral_mono (((integrable_const k).sub iF).sub ((sq.1.const_mul _).add (iA.const_mul _))) ib fun y => ?_
    have f1 : k - max (best y) 0 ≤ F y := le_max_left _ _
    have b1 := le_best y i₀
    by_cases h : best y < 0
    · simp only [Set.indicator_of_mem (show y ∈ {y : ι → ℝ | best y < 0} from h)]
      rw [max_eq_right h.le] at f1
      have : e / 2 * y i₀ ^ 2 + 1 / (2 * e) * 1 = -y i₀ + e / 2 * (y i₀ + 1 / e) ^ 2 := by field_simp; ring
      have := (show 0 ≤ e / 2 * (y i₀ + 1 / e) ^ 2 by positivity); linarith
    · simp only [Set.indicator_of_notMem (show y ∉ {y : ι → ℝ | best y < 0} from h)]
      rw [max_eq_left (not_lt.1 h)] at f1
      have := (show 0 ≤ e / 2 * y i₀ ^ 2 by positivity); linarith
  have i1 : Integrable (fun y => k - F y) μ := (integrable_const k).sub iF
  have i2 : Integrable (fun y : ι → ℝ => e / 2 * (y i₀) ^ 2) μ := sq.1.const_mul _
  have i3 : Integrable (fun y : ι → ℝ => 1 / (2 * e) * {y : ι → ℝ | best y < 0}.indicator (fun _ => (1 : ℝ)) y) μ := iA.const_mul _
  have i4 : Integrable (fun y : ι → ℝ => e / 2 * (y i₀) ^ 2 + 1 / (2 * e) * {y : ι → ℝ | best y < 0}.indicator (fun _ => (1 : ℝ)) y) μ := i2.add i3
  rw [integral_sub i1 i4, integral_sub (integrable_const k) iF, integral_add i2 i3, integral_const_mul, integral_const_mul, sv] at main
  simp only [integral_const, probReal_univ, one_smul] at main
  have m2 := mul_le_mul_of_nonneg_left vA (show 0 ≤ 1 / (2 * e) by positivity)
  have m3 : 1 / (2 * e) * (0.14 * (64 / k ^ 8)) ≤ 0.04 / k := by
    have : 1 / (2 * e) * (0.14 * (64 / k ^ 8)) = 35.84 / k ^ 7 := by rw [he]; field_simp; norm_num
    rw [this, div_le_div_iff₀ (by positivity) k0]
    have : (4 : ℝ) ^ 6 ≤ k ^ 6 := pow_le_pow_left₀ (by norm_num) k4 6
    nlinarith [mul_le_mul_of_nonneg_right this k0.le, show k ^ 7 = k ^ 6 * k by ring]
  have m4 : e / 2 * 1 = 0.0625 / k := by rw [he]; field_simp; norm_num
  have m5 : 1 / (4 * k) = 0.25 / k := by field_simp; norm_num
  have m6 : 0.14 / k + 0.0625 / k + 0.04 / k ≤ 0.25 / k := by rw [← add_div, ← add_div]; exact div_le_div_of_nonneg_right (by norm_num) k0.le
  rw [← hope_zero, hope, m5]; linarith

/-! ### Within a log of the number of ways -/

lemma swap_law (σ : Equiv.Perm ι) (w : ℝ≥0) : (Measure.pi fun _ : ι => gaussianReal 0 w).map (fun y l => y (σ l)) = Measure.pi fun _ : ι => gaussianReal 0 w := by
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply (measurable_pi_iff.2 fun l => measurable_pi_apply (σ l)) (MeasurableSet.univ_pi hs)]
  have : (fun (y : ι → ℝ) l => y (σ l)) ⁻¹' Set.univ.pi s = Set.univ.pi fun l => s (σ.symm l) := by
    ext y; simp only [Set.mem_preimage, Set.mem_univ_pi]
    exact ⟨fun h l => by simpa using h (σ.symm l), fun h l => by simpa using h (σ l)⟩
  rw [this, Measure.pi_pi]
  exact Equiv.prod_comp σ.symm fun l => gaussianReal 0 w (s l)

lemma others_swap (i j : ι) (y : ι → ℝ) : others j (fun l => y (Equiv.swap i j l)) = others i y := by
  refine le_antisymm (sup'_le _ _ fun l hl => ?_) (sup'_le _ _ fun l hl => ?_)
  · refine le_others y fun h => ne_of_mem_erase hl ?_
    exact (Equiv.swap i j).injective (h.trans (Equiv.swap_apply_right i j).symm)
  · have h : Equiv.swap i j l ≠ j := fun h => ne_of_mem_erase hl ((Equiv.swap i j).injective (h.trans (Equiv.swap_apply_left i j).symm))
    have := le_others (fun l => y (Equiv.swap i j l)) h
    simpa only [Equiv.swap_apply_self] using this

/-- Ways alike have one price. -/
lemma worth_same (i j : ι) : worth (0 : ι → ℝ) 1 i = worth (0 : ι → ℝ) 1 j := by
  have me : Measurable fun y : ι → ℝ => 1 / 2 * gaussianPDFReal 0 1⁻¹ (others j y) := ((measurable_gaussianPDFReal _ _).comp (others_meas j)).const_mul _
  have h := integral_map (μ := Measure.pi fun _ : ι => gaussianReal 0 1⁻¹) (measurable_pi_iff.2 fun l => measurable_pi_apply (Equiv.swap i j l)).aemeasurable me.aestronglyMeasurable
  rw [swap_law] at h
  simp only [others_swap] at h
  simp only [worth, law, Pi.zero_apply, Pi.one_apply, Pi.inv_apply]
  rw [h]

lemma worth_is (N : ℕ) (i : ι) : (N : ℝ) * worth (0 : ι → ℝ) 1 i = N * cert (0 : ι → ℝ) 1 / (2 * Fintype.card ι) := by
  have h := worth_sum (ι := ι) N
  rw [sum_congr rfl fun j _ => by rw [worth_same j i], sum_const, card_univ, nsmul_eq_mul] at h
  have d0 : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
  field_simp at h ⊢; linarith

lemma cert_pos : 0 < cert (0 : ι → ℝ) 1 := by
  obtain ⟨i⟩ : Nonempty ι := inferInstance
  have h := worth_is 1 i
  have d0 : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
  have w := worth_pos i
  rw [Nat.cast_one, one_mul, one_mul] at h
  rw [h] at w; by_contra hn
  exact absurd w (not_lt.2 (div_nonpos_of_nonpos_of_nonneg (not_lt.1 hn) (by positivity)))

/-- For any number of ways: a share `min 1 (M² / d) / 2` of the loss can't be escaped, `M` the certainty loss an episode. -/
lemma small {a : ι → ℝ} {N : ℕ} (ha : ∀ i, N * worth 0 1 i ≤ a i) (s : Plan ι N) :
    ENNReal.ofReal (min 1 (cert (0 : ι → ℝ) 1 ^ 2 / Fintype.card ι) * N * (cert (0 : ι → ℝ) 1 / 2)) ≤ lose a N s 0 1 := by
  set M := cert (0 : ι → ℝ) 1 with hM
  have M0 : 0 < M := cert_pos
  have d0 : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
  have h := floor_few (e := M) (a := a) (N := N) M0 (θ := min 1 (M ^ 2 / Fintype.card ι)) (le_min zero_le_one (by positivity)) (min_le_left _ _) (fun i => ?_) s
  · rwa [← hM, show M - M / 2 = M / 2 by ring] at h
  · refine le_trans ?_ (ha i)
    rw [worth_is, ← hM]
    calc _ ≤ M ^ 2 / Fintype.card ι * (1 / (2 * M)) * N := by gcongr; exact min_le_right _ _
      _ = _ := by field_simp

/-- Many ways (about 335,000 or more): `1 / (3200 log d)` of the loss can't be escaped. -/
lemma large (hd : 10 * Real.exp (3 / 2) ≤ Fintype.card ι * bell 4) {a : ι → ℝ} {N : ℕ} (ha : ∀ i, N * worth 0 1 i ≤ a i) (s : Plan ι N) :
    ∃ x : ℝ, 0 ≤ x ∧ ENNReal.ofReal x ≤ lose a N s 0 1 ∧ N * cert (0 : ι → ℝ) 1 ≤ 3200 * Real.log (Fintype.card ι) * x := by
  have d0 : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.2 Fintype.card_pos
  have d1 : (1 : ℝ) ≤ Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have ee : 1 ≤ Real.exp (3 / 2) := Real.one_le_exp (by norm_num)
  set h := √(2 * Real.log (Fintype.card ι)) with hh
  have lg : 0 ≤ 2 * Real.log (Fintype.card ι) := mul_nonneg zero_le_two (Real.log_nonneg d1)
  have hs : h ^ 2 = 2 * Real.log (Fintype.card ι) := Real.sq_sqrt lg
  have hc : Real.exp (h ^ 2 / 2) = Fintype.card ι := by rw [hs, mul_div_cancel_left₀ _ two_ne_zero, Real.exp_log d0]
  have h0 : 0 ≤ h := Real.sqrt_nonneg _
  have bh : Fintype.card ι * bell h ≤ 1 := by
    rw [← hc]; refine (mul_le_mul_of_nonneg_left (bell_le h) (Real.exp_pos _).le).trans ?_
    rw [mul_div_assoc', ← Real.exp_add, add_neg_cancel, Real.exp_zero]; norm_num
  have h4 : 4 ≤ h := by
    by_contra hn
    have : bell 4 ≤ bell h := by
      rw [bell_shift h 4]; exact le_mul_of_one_le_right (bell_pos 4).le (Real.one_le_exp (by nlinarith [not_le.1 hn]))
    have := mul_le_mul_of_nonneg_left this d0.le; linarith
  obtain ⟨k, ⟨k4, kh⟩, hk⟩ : ∃ k ∈ Set.Icc 4 h, 2 * Real.exp (3 / 2) * (1 + k) - Fintype.card ι * bell k = 0 := by
    have ct : ContinuousOn (fun k : ℝ => 2 * Real.exp (3 / 2) * (1 + k) - Fintype.card ι * bell k) (Set.Icc 4 h) := by
      simp only [bell_eq]; fun_prop
    exact intermediate_value_Icc h4 ct ⟨by linarith, by nlinarith⟩
  have hk : Fintype.card ι * bell k = 2 * Real.exp (3 / 2) * (1 + k) := by linarith
  have k0 : 0 < k := by linarith
  have low := best_low k4 hk
  have up := best_high (ι := ι) h0 hc
  set M := cert (0 : ι → ℝ) 1 with hM
  set c := k - 1 / (2 * k) with hc'
  have ik : 1 / (2 * k) ≤ 1 / 8 := one_div_le_one_div_of_le (by norm_num) (by linarith)
  have ik0 : 0 < 1 / (2 * k) := by positivity
  have c3 : 3 ≤ c := by linarith
  have ee1 := e_up
  have h12 : Real.exp (1 / 2) ≤ 1.65 := by
    have : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_natCast_mul]; norm_num
    nlinarith [Real.exp_pos (1 / 2 : ℝ)]
  have e22 : Real.exp (3 / 2) * Real.exp (1 / 2) ≤ 7.4 := by
    rw [← Real.exp_add, show (3 / 2 + 1 / 2 : ℝ) = 1 + 1 by norm_num, Real.exp_add]; nlinarith [Real.exp_pos (1 : ℝ)]
  have bc : bell c ≤ bell k * Real.exp (1 / 2) := by
    rw [bell_shift c k]
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (bell_pos k).le
    have : k ^ 2 - c ^ 2 = 1 - (1 / (2 * k)) ^ 2 := by rw [hc']; field_simp; ring
    rw [this]; nlinarith [sq_nonneg (1 / (2 * k))]
  have tl : tail c ≤ 1 / 2 := by
    have h1 : gaussianReal 0 1 (Set.Ioi c) ≤ ENNReal.ofReal (Real.exp (-(c ^ 2 / (2 * ((1 : ℝ≥0) : ℝ))))) := (measure_mono Set.Ioi_subset_Ici_self).trans (tail_up one_ne_zero (by linarith))
    have h2 : tail c ≤ Real.exp (-(c ^ 2 / (2 * ((1 : ℝ≥0) : ℝ)))) := ENNReal.toReal_le_of_le_ofReal (Real.exp_pos _).le h1
    refine h2.trans ((Real.exp_le_exp.2 (show _ ≤ (-2 : ℝ) by simp only [NNReal.coe_one]; nlinarith)).trans (e2.trans (by norm_num)))
  have b8 : 2 * bell c ≤ 1 / (8 * k) := by
    have q := Real.quadratic_le_exp_of_nonneg (show 0 ≤ k ^ 2 / 4 by positivity)
    have q2 : k ^ 4 / 32 ≤ Real.exp (k ^ 2 / 4) := by nlinarith [sq_nonneg k]
    have q3 : (k ^ 4 / 32) ^ 2 ≤ Real.exp (k ^ 2 / 4) ^ 2 := pow_le_pow_left₀ (by positivity) q2 2
    have q4 : Real.exp (k ^ 2 / 4) ^ 2 = Real.exp (k ^ 2 / 2) := by rw [← Real.exp_natCast_mul]; congr 1; push_cast; ring
    have q5 : 16 * k ≤ (k ^ 4 / 32) ^ 2 := by
      have : (4 : ℝ) ^ 7 ≤ k ^ 7 := pow_le_pow_left₀ (by norm_num) k4 7
      have e : (k ^ 4 / 32) ^ 2 = k ^ 7 * k / 1024 := by ring
      rw [e]; nlinarith [mul_le_mul_of_nonneg_right this k0.le]
    have q6 : bell k ≤ 1 / (16 * k) / 2 := (bell_le k).trans (div_le_div_of_nonneg_right (by
      rw [Real.exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by positivity) (q5.trans (q3.trans q4.le))) zero_le_two)
    have q7 := mul_le_mul q6 h12 (Real.exp_pos _).le (by positivity)
    refine (mul_le_mul_of_nonneg_left (bc.trans q7) zero_le_two).trans ?_
    rw [show 2 * (1 / (16 * k) / 2 * 1.65) = (1.65 / 2) * (1 / (8 * k)) by field_simp; norm_num]
    exact mul_le_of_le_one_left (by positivity) (by norm_num)
  have pr : ∀ i, 1 / 160 * (2 * bell c) * N ≤ a i := fun i => by
    refine le_trans ?_ (ha i)
    rw [worth_is, ← hM]
    have h1 : Fintype.card ι * bell c ≤ 14.8 * (1 + k) := by
      calc _ ≤ Fintype.card ι * (bell k * Real.exp (1 / 2)) := mul_le_mul_of_nonneg_left bc d0.le
        _ = 2 * (1 + k) * (Real.exp (3 / 2) * Real.exp (1 / 2)) := by rw [← mul_assoc, hk]; ring
        _ ≤ 2 * (1 + k) * 7.4 := by gcongr
        _ = _ := by ring
    have h2 : 1 / 80 * (Fintype.card ι * bell c) ≤ M / 2 := by
      have : 1 / (4 * k) ≤ 1 / 16 := one_div_le_one_div_of_le (by norm_num) (by linarith)
      linarith
    rw [le_div_iff₀ (by positivity)]
    have := mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg (α := ℝ) N); linarith
  have fl := floor_line tl (by norm_num) (by norm_num) pr s
  refine ⟨N / (1280 * k), by positivity, (ENNReal.ofReal_le_ofReal ?_).trans fl, ?_⟩
  · have g : 1 / (8 * k) ≤ M - (c + 2 * bell c) := by
      have : 1 / (2 * k) = 1 / (4 * k) + 1 / (4 * k) := by field_simp; norm_num
      have : 1 / (4 * k) = 1 / (8 * k) + 1 / (8 * k) := by field_simp; norm_num
      linarith
    calc N / (1280 * k) = 1 / 160 * N * (1 / (8 * k)) := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left g (by positivity)
  · have h1 : M * k ≤ 5 / 4 * h ^ 2 := by nlinarith [mul_le_mul_of_nonneg_left kh (cert_pos (ι := ι)).le, mul_le_mul_of_nonneg_right (show M ≤ 5 / 4 * h by linarith) k0.le, mul_le_mul_of_nonneg_left kh h0]
    have h2 : 3200 * Real.log (Fintype.card ι) = 1280 * (5 / 4 * h ^ 2) := by rw [hs]; ring
    rw [h2]
    calc N * M = 1280 * (M * k) * (N / (1280 * k)) := by field_simp
      _ ≤ _ := by gcongr

/-- **At rest, many ways alike and apart: within a log of the number of ways of any agent.** If no way is worth its price at first sight, then living by the mean, and so any agent that asks only what is worth it, loses at most `C (1 + log d)` times what any other agent does, whatever it asks, when, and by what answers. `C` is one number for any number of ways, episodes and prices. -/
theorem within_log : ∃ C : ℝ, 0 < C ∧ ∀ (k N : ℕ) (a : Fin (k + 2) → ℝ), (∀ i, N * worth 0 1 i ≤ a i) → ∀ s s' : Plan (Fin (k + 2)) N, Sighted a N N s 0 1 →
    lose a N s 0 1 ≤ ENNReal.ofReal (C * (1 + Real.log (k + 2))) * lose a N s' 0 1 := by
  obtain ⟨D, hD⟩ := exists_nat_ge (10 * Real.exp (3 / 2) / bell 4)
  set f : ℕ → ℝ := fun k => 2 / min 1 (cert (0 : Fin (k + 2) → ℝ) 1 ^ 2 / Fintype.card (Fin (k + 2))) with hf
  have f0 : ∀ k, 0 < f k := fun k => div_pos two_pos (lt_min one_pos (div_pos (pow_pos cert_pos 2) (Nat.cast_pos.2 Fintype.card_pos)))
  have S0 : 0 ≤ ∑ k ∈ range D, f k := sum_nonneg fun k _ => (f0 k).le
  refine ⟨3200 + ∑ k ∈ range D, f k, by positivity, fun k N a ha s s' hs => ?_⟩
  have lg : 0 ≤ Real.log ((k : ℝ) + 2) := Real.log_nonneg (by linarith [Nat.cast_nonneg (α := ℝ) k])
  have M0 : 0 < cert (0 : Fin (k + 2) → ℝ) 1 := cert_pos
  have cd : ((Fintype.card (Fin (k + 2)) : ℕ) : ℝ) = k + 2 := by simp
  have st := stays ha N s hs
  rw [inv_one] at st
  rw [st, ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  have fin : ∀ x : ℝ, 0 ≤ x → ENNReal.ofReal x ≤ lose a N s' 0 1 → N * cert (0 : Fin (k + 2) → ℝ) 1 ≤ (3200 + ∑ k ∈ range D, f k) * (1 + Real.log (k + 2)) * x →
      ENNReal.ofReal (N * cert (0 : Fin (k + 2) → ℝ) 1) ≤ ENNReal.ofReal ((3200 + ∑ k ∈ range D, f k) * (1 + Real.log (k + 2))) * lose a N s' 0 1 := fun x _ h1 h2 => by
    refine (ENNReal.ofReal_le_ofReal h2).trans ?_
    rw [ENNReal.ofReal_mul (by positivity)]; exact mul_le_mul' le_rfl h1
  by_cases hk : k < D
  · refine fin _ ?_ (small ha s') ?_
    · have := lt_min one_pos (div_pos (pow_pos M0 2) (Nat.cast_pos (α := ℝ).2 (Fintype.card_pos (α := Fin (k + 2)))))
      positivity
    · have mn := lt_min one_pos (div_pos (pow_pos M0 2) (Nat.cast_pos (α := ℝ).2 (Fintype.card_pos (α := Fin (k + 2)))))
      have h1 : f k ≤ (3200 + ∑ k ∈ range D, f k) * (1 + Real.log (k + 2)) := by
        have := single_le_sum (f := f) (fun i _ => (f0 i).le) (mem_range.2 hk)
        exact (by linarith : f k ≤ 3200 + ∑ k ∈ range D, f k).trans (le_mul_of_one_le_right (by positivity) (by linarith))
      refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_right h1 (by positivity))
      rw [hf]; field_simp
  · obtain ⟨x, x0, h1, h2⟩ := large (ι := Fin (k + 2)) (by
      rw [cd, ← div_le_iff₀ (bell_pos 4)]; refine hD.trans ?_
      have : (D : ℝ) ≤ k := by exact_mod_cast not_lt.1 hk
      linarith) ha s'
    refine fin x x0 h1 (h2.trans (mul_le_mul_of_nonneg_right ?_ x0))
    rw [cd]
    calc 3200 * Real.log ((k : ℝ) + 2) ≤ 3200 * (1 + Real.log (k + 2)) := by linarith
      _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith) (by linarith)

/-! ### Dearer rules don't escape -/

lemma lose_times {K : ℝ} (K1 : 1 ≤ K) {a : ι → ℝ} (ha : ∀ i, 0 ≤ a i) : ∀ n (s : Plan ι n) (m : ι → ℝ) (p : ι → ℝ≥0), lose (fun i => K * a i) n s m p ≤ ENNReal.ofReal K * lose a n s m p
  | 0, _, _, _ => by simp [lose]
  | n + 1, s, m, p => by
    rw [lose, lose, mul_add, ← ENNReal.ofReal_mul (by linarith), ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    refine add_le_add (ENNReal.ofReal_le_ofReal ?_) (lintegral_mono fun y => lose_times K1 ha n _ _ _)
    rw [mul_add, mul_sum]
    exact add_le_add (le_of_eq (sum_congr rfl fun i _ => by ring)) (le_mul_of_one_le_left (cert_nonneg _ _) K1)

/-- **Nor is it the size of the price**: let the agent ask whatever is worth `1 / K` of its cost at first sight, for any `K`. It still asks nothing somewhere, and loses `C` times as much as another. -/
theorem no_factor (K C : ℝ) (hK : 1 ≤ K) (hC : 0 ≤ C) : ∃ (k N : ℕ) (a : Fin (k + 2) → ℝ) (s' : Plan (Fin (k + 2)) N), 0 < N ∧ (∀ i, 0 < a i) ∧
    ∀ s : Plan (Fin (k + 2)) N, Sighted (fun i => a i / K) N N s 0 1 → lose a N s 0 1 = N * ENNReal.ofReal (cert (0 : Fin (k + 2) → ℝ) 1) ∧ ENNReal.ofReal C * lose a N s' 0 1 ≤ lose a N s 0 1 := by
  have K0 : 0 < K := by linarith
  obtain ⟨k, N, a, s', N0, a0, hw, h⟩ := no_constant (C * K) (by positivity)
  have e : (fun i => K * a i / K) = a := funext fun i => mul_div_cancel_left₀ _ K0.ne'
  refine ⟨k, N, fun i => K * a i, s', N0, fun i => mul_pos K0 (a0 i), fun s hs => ?_⟩
  rw [e] at hs
  have l1 : lose (fun i => K * a i) N s 0 1 = N * ENNReal.ofReal (cert (0 : Fin (k + 2) → ℝ) 1) := by
    have := stays (a := a) hw
    have gen : ∀ n (s : Plan (Fin (k + 2)) n), Sighted a N n s 0 1 → lose (fun i => K * a i) n s 0 1 = n * ENNReal.ofReal (cert (0 : Fin (k + 2) → ℝ) 1⁻¹) := fun n => by
      induction n with
      | zero => intro s _; simp [lose]
      | succ n ih =>
        intro s hs
        have z : s.1 = 0 := funext fun i => by_contra fun hi => absurd (hs.1 i hi) (not_lt.2 (hw i))
        have hs2 := hs.2 0
        rw [z, add_zero] at hs2
        rw [asks_none _ s z, ih _ hs2]; push_cast; ring
    rw [gen N s hs, inv_one]
  refine ⟨l1, ?_⟩
  rw [l1, ← (h s hs).1]
  refine le_trans (mul_le_mul' le_rfl (lose_times hK (fun i => (a0 i).le) N s' 0 1)) ?_
  rw [← mul_assoc, ← ENNReal.ofReal_mul hC]; exact (h s hs).2
end Floor

/-! ### The slope is always there -/

section Slope
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [MeasurableSpace E] {top : E → ℝ} {μ : Measure E} [IsProbabilityMeasure μ]

/-- If the hope is finite a little beyond the belief's own width too, the slope is there, for any convex best pay and any belief. -/
theorem slope_is (hc : ConvexOn ℝ Set.univ top) (m : E) {R : ℝ} (hR : 1 < R) (i : ∀ r : ℝ, 0 ≤ r → r ≤ R → Integrable (fun v => top (m + r • (v - m))) μ) :
    ∃ S, HasDerivWithinAt (fun t : ℝ => ∫ v, top v ∂μ - ∫ v, top (m + (√(1 + t))⁻¹ • (v - m)) ∂μ) S (Set.Ici 0) 0 := by
  set g : ℝ → ℝ := fun r => ∫ v, top (m + r • (v - m)) ∂μ with hg
  have cg : ConvexOn ℝ (Set.Icc 0 R) g := by
    refine ⟨convex_Icc 0 R, fun x hx y hy a b ha hb hab => ?_⟩
    have ix := (i x hx.1 hx.2).const_mul a
    have iy := (i y hy.1 hy.2).const_mul b
    have h := (convex_Icc 0 R) hx hy ha hb hab
    simp only [smul_eq_mul, hg] at h ⊢
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add ix iy]
    refine integral_mono (i _ h.1 h.2) (ix.add iy) fun v => ?_
    have := hc.2 (Set.mem_univ (m + x • (v - m))) (Set.mem_univ (m + y • (v - m))) ha hb hab
    simp only [smul_eq_mul] at this
    refine le_trans (le_of_eq ?_) this
    congr 1
    obtain rfl : b = 1 - a := by linarith
    module
  have d := (cg.hasDerivWithinAt_leftDeriv_of_mem_interior (x := 1) (by rw [interior_Icc]; exact ⟨one_pos, hR⟩)).Iic_of_Iio
  have r0 : (√(1 + (0 : ℝ)))⁻¹ = 1 := by simp
  have d1 : HasDerivAt (fun t : ℝ => (√(1 + t))⁻¹) (-(1 / 2)) 0 := by
    have h1 : HasDerivAt (fun t : ℝ => 1 + t) 1 0 := (hasDerivAt_id (0 : ℝ)).const_add 1
    refine ((h1.sqrt (by norm_num)).inv (by norm_num)).congr_deriv ?_; norm_num
  rw [← r0] at d
  have d2 := HasDerivWithinAt.comp (0 : ℝ) (h := fun t : ℝ => (√(1 + t))⁻¹) d d1.hasDerivWithinAt (s := Set.Ici 0) fun t (ht : 0 ≤ t) => by
    rw [r0]; exact inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 (by linarith))
  exact ⟨_, d2.const_sub (∫ v, top v ∂μ)⟩

/-- **Closed**: with bounded keys (so a best pay that is `K`-Lipschitz in what is hidden) and a belief with a mean size, nothing else need be asked of `loss_slope`. -/
theorem slope_closed [OpensMeasurableSpace E] [SecondCountableTopology E] (hc : ConvexOn ℝ Set.univ top) {K : ℝ≥0} (hl : LipschitzWith K top) (m : E) (hv : Integrable (fun v => ‖v - m‖) μ) :
    ∃ S, HasDerivWithinAt (fun t : ℝ => ∫ v, top v ∂μ - ∫ v, top (m + (√(1 + t))⁻¹ • (v - m)) ∂μ) S (Set.Ici 0) 0 ∧ ∫ v, top v ∂μ - top m ≤ 2 * S ∧
      ∀ (n : ℕ) (e : ℝ), n * S ≤ e → n * (∫ v, top v ∂μ - top m) ≤ 2 * e := by
  have i : ∀ r : ℝ, Integrable (fun v => top (m + r • (v - m))) μ := fun r => by
    have ct : Continuous fun v => top (m + r • (v - m)) := hl.continuous.comp (by fun_prop)
    refine ((integrable_const |top m|).add (hv.const_mul (K * |r|))).mono' ct.aestronglyMeasurable (.of_forall fun v => ?_)
    have h := hl.dist_le_mul (m + r • (v - m)) m
    rw [Real.dist_eq, dist_eq_norm, add_sub_cancel_left, norm_smul, Real.norm_eq_abs, ← mul_assoc] at h
    have := abs_add_le (top (m + r • (v - m)) - top m) (top m)
    rw [sub_add_cancel] at this
    simp only [Pi.add_apply, Real.norm_eq_abs]; linarith
  obtain ⟨S, hS⟩ := slope_is hc m one_lt_two fun r _ _ => i r
  exact ⟨S, hS, loss_slope hc m (fun r _ _ => i r) hS, fun n e h => rest hc m (fun r _ _ => i r) hS n h⟩
end Slope

/-! ### For a normal belief it is half the width times the bend, summed -/

section Normal
variable {κ : Type*} [Fintype κ] [DecidableEq κ]

/-- Standard normal in every coordinate; any normal belief is `m + A z`. -/
noncomputable def std (κ : Type*) [Fintype κ] : Measure (κ → ℝ) := Measure.pi fun _ => gaussianReal 0 1
instance : IsProbabilityMeasure (std κ) := by unfold std; infer_instance

def sq (z : κ → ℝ) : ℝ := ∑ j, z j ^ 2
noncomputable def dens (z : κ → ℝ) : ℝ := ∏ j, gaussianPDFReal 0 1 (z j)

lemma sq_nn (z : κ → ℝ) : 0 ≤ sq z := sum_nonneg fun _ _ => sq_nonneg _
lemma one_sq (z : κ → ℝ) (i : κ) : z i ^ 2 ≤ sq z := single_le_sum (f := fun j => z j ^ 2) (fun _ _ => sq_nonneg _) (mem_univ i)
lemma sq_smul (u : ℝ) (z : κ → ℝ) : sq (u • z) = u ^ 2 * sq z := by simp only [sq, Pi.smul_apply, smul_eq_mul, mul_pow, mul_sum]
lemma sq_cont : Continuous (sq (κ := κ)) := by unfold sq; fun_prop

lemma dens_eq (z : κ → ℝ) : dens z = (√(2 * Real.pi))⁻¹ ^ Fintype.card κ * Real.exp (-(sq z / 2)) := by
  simp only [dens, gaussianPDFReal_def, NNReal.coe_one, mul_one, sub_zero, prod_mul_distrib, prod_const, card_univ, ← Real.exp_sum]
  congr 2; rw [sq, sum_div, ← sum_neg_distrib]; exact sum_congr rfl fun _ _ => by ring

lemma std_dens : std κ = (volume : Measure (κ → ℝ)).withDensity fun z => ENNReal.ofReal (dens z) := by
  unfold std
  refine Measure.pi_eq fun s hs => ?_
  have i : Integrable (dens (κ := κ)) := Integrable.fintype_prod (f := fun _ : κ => gaussianPDFReal 0 1) fun _ => integrable_gaussianPDFReal 0 1
  rw [withDensity_apply _ (.univ_pi hs), ← ofReal_integral_eq_lintegral_ofReal i.integrableOn (.of_forall fun z => prod_nonneg fun _ _ => gaussianPDFReal_nonneg _ _ _), volume_pi, Measure.restrict_pi_pi]
  simp only [dens]
  rw [integral_fintype_prod_eq_prod (fun _ : κ => gaussianPDFReal 0 1), ENNReal.ofReal_prod_of_nonneg fun _ _ => integral_nonneg fun _ => gaussianPDFReal_nonneg _ _ _]
  exact prod_congr rfl fun j _ => (gaussianReal_apply_eq_integral 0 one_ne_zero (s j)).symm

lemma to_vol (g : (κ → ℝ) → ℝ) : ∫ z, g z ∂std κ = ∫ z, dens z * g z := by
  have dn : ∀ z : κ → ℝ, 0 ≤ dens z := fun z => prod_nonneg fun _ _ => gaussianPDFReal_nonneg _ _ _
  have me : Measurable (dens (κ := κ)) := by
    have : dens (κ := κ) = fun z => (√(2 * Real.pi))⁻¹ ^ Fintype.card κ * Real.exp (-(sq z / 2)) := funext dens_eq
    rw [this]; exact (((sq_cont.div_const 2).neg.rexp).const_mul _).measurable
  rw [std_dens, integral_withDensity_eq_integral_toReal_smul me.ennreal_ofReal (.of_forall fun _ => ENNReal.ofReal_lt_top)]
  exact integral_congr_ae (.of_forall fun z => by simp only [ENNReal.toReal_ofReal (dn z), smul_eq_mul])

lemma scaled (f : (κ → ℝ) → ℝ) {u : ℝ} (hu : 0 < u) : ∫ z, f (u⁻¹ • z) ∂std κ = u ^ Fintype.card κ * ∫ z, f z * Real.exp (-((u ^ 2 - 1) * (sq z / 2))) ∂std κ := by
  have e : (fun z : κ → ℝ => dens z * (f z * Real.exp (-((u ^ 2 - 1) * (sq z / 2))))) = fun y => dens (u • y) * f y := funext fun z => by
    rw [dens_eq, dens_eq, sq_smul, show -(u ^ 2 * sq z / 2) = -(sq z / 2) + -((u ^ 2 - 1) * (sq z / 2)) by ring, Real.exp_add]; ring
  have h := Measure.integral_comp_smul (volume : Measure (κ → ℝ)) (fun y => dens (u • y) * f y) u⁻¹
  have e2 : ∀ z : κ → ℝ, u • u⁻¹ • z = z := fun z => smul_inv_smul₀ hu.ne' z
  rw [to_vol, to_vol, e]
  simp only [e2] at h
  rw [h, Module.finrank_fintype_fun_eq_card, inv_pow, inv_inv, abs_of_pos (pow_pos hu _), smul_eq_mul]

lemma shifted (f : (κ → ℝ) → ℝ) (i : κ) (h : ℝ) : ∫ z, f (z + h • Pi.single i 1) ∂std κ = Real.exp (-(h ^ 2 / 2)) * ∫ z, f z * Real.exp (h * z i) ∂std κ := by
  rw [to_vol, to_vol, ← integral_const_mul]
  rw [← integral_add_right_eq_self (μ := (volume : Measure (κ → ℝ))) (fun z => Real.exp (-(h ^ 2 / 2)) * (dens z * (f z * Real.exp (h * z i)))) (h • Pi.single i 1)]
  refine integral_congr_ae (.of_forall fun z => ?_)
  have : sq (z + h • Pi.single i 1) = sq z + 2 * h * z i + h ^ 2 := by
    have e : ∀ j, (z + h • (Pi.single i 1 : κ → ℝ)) j ^ 2 = z j ^ 2 + if j = i then 2 * h * z j + h ^ 2 else 0 := fun j => by
      by_cases hj : j = i
      · subst hj; simp; ring
      · simp [hj]
    simp only [sq, e, sum_add_distrib, sum_ite_eq', mem_univ, ite_true]; ring
  simp only [dens_eq, this, Pi.add_apply, Pi.smul_apply, Pi.single_eq_same, smul_eq_mul, mul_one]
  rw [show -((sq z + 2 * h * z i + h ^ 2) / 2) = -(sq z / 2) + (-(h * z i) + -(h ^ 2 / 2)) by ring, Real.exp_add, Real.exp_add]
  rw [show h * (z i + h) = h * z i + (h ^ 2 / 2 + h ^ 2 / 2) by ring, Real.exp_add, Real.exp_add]
  have a1 : Real.exp (-(h * z i)) * Real.exp (h * z i) = 1 := by rw [← Real.exp_add]; simp
  have a2 : Real.exp (-(h ^ 2 / 2)) * Real.exp (h ^ 2 / 2) = 1 := by rw [← Real.exp_add]; simp
  linear_combination (-((√(2 * Real.pi))⁻¹ ^ Fintype.card κ * Real.exp (-(sq z / 2)) * f (z + h • Pi.single i 1))) * (a1 * (Real.exp (-(h ^ 2 / 2)) * Real.exp (h ^ 2 / 2)) ^ 2 + a2 * (1 + Real.exp (-(h ^ 2 / 2)) * Real.exp (h ^ 2 / 2)))

lemma quarter : Integrable (fun z => Real.exp (sq z / 4)) (std κ) := by
  have one : Integrable (fun x : ℝ => Real.exp (x ^ 2 / 4)) (gaussianReal 0 1) := by
    rw [gaussianReal_of_var_ne_zero 0 one_ne_zero, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF 0 1) (.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine ((integrable_exp_neg_mul_sq (b := 1 / 4) (by norm_num)).const_mul (√(2 * Real.pi))⁻¹).congr (.of_forall fun x => ?_)
    simp only [toReal_gaussianPDF, gaussianPDFReal_def, smul_eq_mul, NNReal.coe_one, mul_one, sub_zero]
    rw [mul_assoc, ← Real.exp_add]; congr 2; ring
  refine (Integrable.fintype_prod (μ := fun _ : κ => gaussianReal 0 1) fun _ => one).congr (.of_forall fun z => ?_)
  simp only [← Real.exp_sum, sq, sum_div]

lemma small_abs (x : ℝ) : |x| ≤ 4 * Real.exp (x ^ 2 / 16) := by
  have := Real.add_one_le_exp (x ^ 2 / 16); nlinarith [sq_nonneg (|x| - 2), sq_abs x]

lemma tilt {g : (κ → ℝ) → ℝ} (gc : Continuous g) {C : ℝ} (hC : ∀ z, |g z| ≤ C * Real.exp (sq z / 8)) (i : κ) {h₀ : ℝ} (hh : |h₀| < 1) :
    HasDerivAt (fun h => ∫ z, g z * Real.exp (h * z i) ∂std κ) (∫ z, g z * z i * Real.exp (h₀ * z i) ∂std κ) h₀ := by
  have C0 : 0 ≤ C := by by_contra hn; nlinarith [hC 0, abs_nonneg (g 0), Real.exp_pos (sq (0 : κ → ℝ) / 8)]
  have big : ∀ (z : κ → ℝ) (h : ℝ), |h| ≤ 2 → |g z| * ((1 + |z i|) * Real.exp (h * z i)) ≤ C * Real.exp 36 * Real.exp (sq z / 4) := fun z h h2 => by
    have a1 : 1 + |z i| ≤ Real.exp |z i| := by linarith [Real.add_one_le_exp |z i|]
    have a2 : h * z i ≤ 2 * |z i| := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h2 (abs_nonneg _))
    have a3 : 3 * |z i| ≤ 36 + sq z / 8 := by nlinarith [sq_nonneg (|z i| - 12), sq_abs (z i), one_sq z i, sq_nn z]
    calc _ ≤ C * Real.exp (sq z / 8) * (Real.exp |z i| * Real.exp (2 * |z i|)) := by gcongr; exact hC z
      _ = C * (Real.exp (sq z / 8) * Real.exp (3 * |z i|)) := by rw [← Real.exp_add]; ring_nf
      _ ≤ C * (Real.exp (sq z / 8) * Real.exp (36 + sq z / 8)) := by gcongr
      _ = _ := by rw [Real.exp_add, show sq z / 4 = sq z / 8 + sq z / 8 by ring, Real.exp_add]; ring
  have q := (quarter (κ := κ)).const_mul (C * Real.exp 36)
  have hb : ∀ h ∈ Metric.ball h₀ 1, |h| ≤ 2 := fun h hm => by
    rw [Metric.mem_ball, Real.dist_eq] at hm
    have := abs_add_le (h - h₀) h₀; rw [sub_add_cancel] at this; linarith
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (F := fun h z => g z * Real.exp (h * z i)) (F' := fun h z => g z * z i * Real.exp (h * z i)) (bound := fun z => C * Real.exp 36 * Real.exp (sq z / 4))
    (Metric.ball_mem_nhds h₀ one_pos) (.of_forall fun h => (by fun_prop : Continuous fun z : κ → ℝ => g z * Real.exp (h * z i)).aestronglyMeasurable) (q.mono' (by fun_prop : Continuous fun z : κ → ℝ => g z * Real.exp (h₀ * z i)).aestronglyMeasurable (.of_forall fun z => ?_))
    (by fun_prop : Continuous fun z : κ → ℝ => g z * z i * Real.exp (h₀ * z i)).aestronglyMeasurable (.of_forall fun z h hm => ?_) q (.of_forall fun z h _ => ?_)).2
  · rw [Real.norm_eq_abs, abs_mul, Real.abs_exp]
    refine le_trans ?_ (big z h₀ (by linarith))
    gcongr; exact le_mul_of_one_le_left (Real.exp_pos _).le (by linarith [abs_nonneg (z i)])
  · rw [Real.norm_eq_abs, abs_mul, abs_mul, Real.abs_exp, mul_assoc]
    refine le_trans ?_ (big z h (hb h hm))
    gcongr; linarith
  · have := ((hasDerivAt_mul_const (x := h) (z i)).exp).const_mul (g z)
    exact this.congr_deriv (by ring)

lemma squeeze {f : (κ → ℝ) → ℝ} (fc : Continuous f) {C : ℝ} (hC : ∀ z, |f z| ≤ C * Real.exp (sq z / 16)) :
    HasDerivAt (fun t => ∫ z, f z * Real.exp (-(t * (sq z / 2))) ∂std κ) (∫ z, f z * -(sq z / 2) ∂std κ) 0 := by
  have C0 : 0 ≤ C := by by_contra hn; nlinarith [hC 0, abs_nonneg (f 0), Real.exp_pos (sq (0 : κ → ℝ) / 16)]
  have sc := sq_cont (κ := κ)
  have big : ∀ (z : κ → ℝ) (t : ℝ), |t| ≤ 1 / 8 → |f z| * ((1 + sq z / 2) * Real.exp (-(t * (sq z / 2)))) ≤ C * 8 * Real.exp (sq z / 4) := fun z t ht => by
    have s0 := sq_nn z
    have a1 : 1 + sq z / 2 ≤ 8 * Real.exp (sq z / 16) := by linarith [Real.add_one_le_exp (sq z / 16)]
    have a2 : -(t * (sq z / 2)) ≤ sq z / 16 := by nlinarith [neg_abs_le t]
    calc _ ≤ C * Real.exp (sq z / 16) * (8 * Real.exp (sq z / 16) * Real.exp (sq z / 16)) := by gcongr; exact hC z
      _ = C * 8 * Real.exp (3 * (sq z / 16)) := by rw [show 3 * (sq z / 16) = sq z / 16 + sq z / 16 + sq z / 16 by ring, Real.exp_add, Real.exp_add]; ring
      _ ≤ _ := by gcongr; linarith
  have q := (quarter (κ := κ)).const_mul (C * 8)
  have h := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := std κ) (x₀ := (0 : ℝ)) (F := fun t z => f z * Real.exp (-(t * (sq z / 2)))) (F' := fun t z => f z * -(sq z / 2) * Real.exp (-(t * (sq z / 2)))) (bound := fun z => C * 8 * Real.exp (sq z / 4))
    (Metric.ball_mem_nhds 0 (show (0 : ℝ) < 1 / 8 by norm_num)) (.of_forall fun h => (by fun_prop : Continuous fun z : κ → ℝ => f z * Real.exp (-(h * (sq z / 2)))).aestronglyMeasurable) (q.mono' (by fun_prop : Continuous fun z : κ → ℝ => f z * Real.exp (-(0 * (sq z / 2)))).aestronglyMeasurable (.of_forall fun z => ?_))
    (by fun_prop : Continuous fun z : κ → ℝ => f z * -(sq z / 2) * Real.exp (-(0 * (sq z / 2)))).aestronglyMeasurable (.of_forall fun z t hm => ?_) q (.of_forall fun z t _ => ?_)).2
  · simpa using h
  · rw [Real.norm_eq_abs, abs_mul, Real.abs_exp]
    refine le_trans ?_ (big z 0 (by norm_num))
    gcongr; exact le_mul_of_one_le_left (Real.exp_pos _).le (by linarith [sq_nn z])
  · rw [Real.norm_eq_abs, abs_mul, abs_mul, Real.abs_exp, abs_neg, abs_of_nonneg (by linarith [sq_nn z] : 0 ≤ sq z / 2), mul_assoc]
    rw [Metric.mem_ball, Real.dist_eq, sub_zero] at hm
    refine le_trans ?_ (big z t hm.le)
    gcongr; linarith
  · have := (((hasDerivAt_mul_const (x := t) (sq z / 2)).neg).exp).const_mul (f z)
    exact this.congr_deriv (by simp only [Pi.neg_apply]; ring)

/-- **For any normal belief the loss is at most the sum of width times bend.** The belief is `m + A z`, `z` standard normal, so its covariance is `A Aᵀ`, of any rank; `top` is any convex best pay with bounded keys, corners and all. `B i` is the second derivative of the mean pay when the mean is moved along `A e_i`. So `Σ B i` is `tr (C H)`, `C` the covariance and `H` the bend of the hope in the mean. The slope is there from both sides and is half of it. -/
theorem trace {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {top : E → ℝ} (hc : ConvexOn ℝ Set.univ top) {K : ℝ≥0} (hl : LipschitzWith K top) (m : E) (A : (κ → ℝ) →L[ℝ] E) :
    ∃ B : κ → ℝ, (∀ i, ∃ D : ℝ → ℝ, (∀ᶠ h in 𝓝 0, HasDerivAt (fun h : ℝ => ∫ z, top (m + h • A (Pi.single i 1) + A z) ∂std κ) (D h) h) ∧ HasDerivAt D (B i) 0) ∧
      HasDerivAt (fun t : ℝ => ∫ z, top (m + A z) ∂std κ - ∫ z, top (m + (√(1 + t))⁻¹ • A z) ∂std κ) (1 / 2 * ∑ i, B i) 0 ∧
      ∫ z, top (m + A z) ∂std κ - top m ≤ ∑ i, B i := by
  set f : (κ → ℝ) → ℝ := fun z => top (m + A z) with hf
  have fl : LipschitzWith (K * ‖A‖₊) f := hl.comp (LipschitzWith.of_dist_le_mul fun x y => by rw [dist_add_left]; exact A.lipschitzWith.dist_le_mul x y)
  have fc := fl.continuous
  have cf : ConvexOn ℝ Set.univ f := ⟨convex_univ, fun x _ y _ a b ha hb hab => by
    have := hc.2 (Set.mem_univ (m + A x)) (Set.mem_univ (m + A y)) ha hb hab
    refine le_trans (le_of_eq ?_) this
    simp only [hf, map_add, map_smul]; congr 1
    obtain rfl : b = 1 - a := by linarith
    module⟩
  obtain ⟨C, hC⟩ : ∃ C, ∀ z, |f z| ≤ C * Real.exp (sq z / 16) := by
    refine ⟨|f 0| + (K * ‖A‖₊ : ℝ≥0) * 4, fun z => ?_⟩
    have h1 := fl.dist_le_mul z 0
    rw [Real.dist_eq, dist_zero_right] at h1
    have h2 : ‖z‖ ≤ 4 * Real.exp (sq z / 16) := (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => (small_abs (z j)).trans (by gcongr; exact one_sq z j)
    have h3 := abs_add_le (f z - f 0) (f 0); rw [sub_add_cancel] at h3
    have h4 : 1 ≤ Real.exp (sq z / 16) := Real.one_le_exp (by linarith [sq_nn z])
    have h5 := mul_le_mul_of_nonneg_left h2 (K * ‖A‖₊ : ℝ≥0).2
    have h6 := mul_le_mul_of_nonneg_left h4 (abs_nonneg (f 0))
    change ((K * ‖A‖₊ : ℝ≥0) : ℝ) * ‖z‖ ≤ ((K * ‖A‖₊ : ℝ≥0) : ℝ) * _ at h5
    linarith
  have C0 : 0 ≤ C := by by_contra hn; nlinarith [hC 0, abs_nonneg (f 0), Real.exp_pos (sq (0 : κ → ℝ) / 16)]
  have hC1 : ∀ z, |f z| ≤ C * Real.exp (sq z / 8) := fun z => (hC z).trans (by gcongr C * Real.exp ?_; linarith [sq_nn z])
  have hC2 : ∀ (i : κ) z, |f z * z i| ≤ C * 4 * Real.exp (sq z / 8) := fun i z => by
    rw [abs_mul]
    have h2 : |z i| ≤ 4 * Real.exp (sq z / 16) := (small_abs (z i)).trans (by gcongr; exact one_sq z i)
    calc _ ≤ C * Real.exp (sq z / 16) * (4 * Real.exp (sq z / 16)) := mul_le_mul (hC z) h2 (abs_nonneg _) (by positivity)
      _ = _ := by rw [show sq z / 8 = sq z / 16 + sq z / 16 by ring, Real.exp_add]; ring
  have q := quarter (κ := κ)
  have i0 : Integrable f (std κ) := (q.const_mul C).mono' fc.aestronglyMeasurable (.of_forall fun z => (hC z).trans (by gcongr C * Real.exp ?_; linarith [sq_nn z]))
  have i2 : ∀ i, Integrable (fun z => f z * z i * z i) (std κ) := fun i => (q.const_mul (C * 4 * 4)).mono' (by fun_prop : Continuous fun z : κ → ℝ => f z * z i * z i).aestronglyMeasurable (.of_forall fun z => by
    rw [Real.norm_eq_abs, abs_mul]
    have h2 : |z i| ≤ 4 * Real.exp (sq z / 8) := (small_abs (z i)).trans (by gcongr 4 * Real.exp ?_; linarith [one_sq z i, sq_nn z])
    calc _ ≤ C * 4 * Real.exp (sq z / 8) * (4 * Real.exp (sq z / 8)) := mul_le_mul (hC2 i z) h2 (abs_nonneg _) (by positivity)
      _ = _ := by rw [show sq z / 4 = sq z / 8 + sq z / 8 by ring, Real.exp_add]; ring)
  set B : κ → ℝ := fun i => ∫ z, f z * z i * z i ∂std κ - ∫ z, f z ∂std κ with hB
  have slope : HasDerivAt (fun t : ℝ => ∫ z, f z ∂std κ - ∫ z, f ((√(1 + t))⁻¹ • z) ∂std κ) (1 / 2 * ∑ i, B i) 0 := by
    have d1 : HasDerivAt (fun t : ℝ => √(1 + t)) (1 / 2) 0 := by
      have h1 : HasDerivAt (fun t : ℝ => 1 + t) 1 0 := (hasDerivAt_id (0 : ℝ)).const_add 1
      refine (h1.sqrt (by norm_num)).congr_deriv ?_; norm_num
    have d := (((d1.pow (Fintype.card κ)).mul (squeeze fc hC)).const_sub (∫ z, f z ∂std κ))
    have e : ∑ i, ∫ z, f z * z i * z i ∂std κ = ∫ z, f z * sq z ∂std κ := by
      rw [← integral_finsetSum _ fun i _ => i2 i]
      exact integral_congr_ae (.of_forall fun z => by simp only [sq, mul_sum]; exact sum_congr rfl fun _ _ => by ring)
    have e' : ∫ z, f z * -(sq z / 2) ∂std κ = -(1 / 2) * ∫ z, f z * sq z ∂std κ := by
      rw [← integral_const_mul]; exact integral_congr_ae (.of_forall fun z => by ring)
    refine (d.congr_of_eventuallyEq ?_).congr_deriv ?_
    · filter_upwards [Ioi_mem_nhds (show (-1 : ℝ) < 0 by norm_num)] with t (ht : -1 < t)
      have t1 : 0 < 1 + t := by linarith
      rw [scaled f (Real.sqrt_pos.2 t1), Real.sq_sqrt t1.le, add_sub_cancel_left]; rfl
    · simp only [hB, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul, e, e', add_zero, Real.sqrt_one, one_pow, mul_one, zero_mul, neg_zero, Real.exp_zero, one_mul, Pi.pow_apply]; ring
  refine ⟨B, fun i => ?_, ?_, ?_⟩
  · set M : ℝ → ℝ := fun h => ∫ z, f z * Real.exp (h * z i) ∂std κ with hM
    set M' : ℝ → ℝ := fun h => ∫ z, f z * z i * Real.exp (h * z i) ∂std κ with hM'
    have ex : ∀ h : ℝ, HasDerivAt (fun h : ℝ => Real.exp (-(h ^ 2 / 2))) (Real.exp (-(h ^ 2 / 2)) * -h) h := fun h => by
      refine ((((hasDerivAt_id h).pow 2).div_const 2).neg.exp).congr_deriv ?_; simp
    refine ⟨fun h => Real.exp (-(h ^ 2 / 2)) * -h * M h + Real.exp (-(h ^ 2 / 2)) * M' h, ?_, ?_⟩
    · filter_upwards [Metric.ball_mem_nhds (0 : ℝ) one_pos] with h hh
      rw [Metric.mem_ball, Real.dist_eq, sub_zero] at hh
      have e : (fun h : ℝ => ∫ z, top (m + h • A (Pi.single i 1) + A z) ∂std κ) = fun h => Real.exp (-(h ^ 2 / 2)) * M h := funext fun h => by
        rw [hM, ← shifted f i h]
        refine integral_congr_ae (.of_forall fun z => ?_)
        simp only [hf, map_add, map_smul]; congr 1; abel
      rw [e]; exact (ex h).mul (tilt fc hC1 i hh)
    · have t1 := tilt fc hC1 i (h₀ := 0) (by norm_num)
      have t2 := tilt (g := fun z => f z * z i) (by fun_prop) (hC2 i) i (h₀ := 0) (by norm_num)
      refine ((((ex 0).mul (hasDerivAt_neg (0 : ℝ))).mul t1).add ((ex 0).mul t2)).congr_deriv ?_
      simp [hB]; ring
  · simpa only [hf, map_smul] using slope
  · have h := loss_slope (μ := std κ) cf 0 (fun r r0 r1 => ?_) (S := 1 / 2 * ∑ i, B i) (by simpa only [zero_add, sub_zero] using slope.hasDerivWithinAt)
    · have h0 : f 0 = top m := by simp [hf]
      rw [h0] at h; linarith
    · simp only [zero_add, sub_zero]
      have rc : Continuous fun z : κ → ℝ => f (r • z) := fc.comp (continuous_const_smul r)
      refine (q.const_mul C).mono' rc.aestronglyMeasurable (.of_forall fun z => (hC _).trans ?_)
      have r2 : r ^ 2 ≤ 1 := pow_le_one₀ r0 r1
      gcongr C * Real.exp ?_
      rw [sq_smul]; nlinarith [sq_nn z, mul_le_mul_of_nonneg_right r2 (sq_nn z)]
end Normal
end Checks
end BentBelief
end Bamdp

#print axioms Bamdp.BentBelief.Checks.floor_line
#print axioms Bamdp.BentBelief.Checks.floor_few
#print axioms Bamdp.BentBelief.Checks.best_low
#print axioms Bamdp.BentBelief.Checks.within_log
#print axioms Bamdp.BentBelief.Checks.no_factor
#print axioms Bamdp.BentBelief.Checks.slope_closed
#print axioms Bamdp.BentBelief.Checks.trace
