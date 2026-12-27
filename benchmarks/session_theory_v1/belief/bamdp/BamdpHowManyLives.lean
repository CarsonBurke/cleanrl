import BamdpOwnMoves

/-!
# How many tries it takes to find what goes with what

`BamdpShapeOfVariation`: the return itself tells which two things have to go together, through how they vary together. How many tries does that take? Here is what NO agent can beat, whatever it computes, holds or varies.

At each try the agent does any `z` it likes, by all it has seen so far, and is shown `d` numbers: a known mean `m₀ z`, a hidden part `g θ z`, and normal noise of variance `v`. One of finitely many hidden `θ` is true.

* `spread`: let the squares of the hidden parts be at most `G²` in the mean over `θ`, at every `z`. Then no test, whatever the agent does for `n` tries, tells the `θ` from their absence by more than `√(n G² / v) / 2` in the mean over `θ`.
* `named`: so the chance to name the true one is at most `1 / (number of θ) + √(n G² / v) / 2`.
* `pairs`: let one of `D` ways to look help one of `D'` ways to use, by `k w_i r_j`, with `|w|² ≤ A` and `|r|² ≤ B`. Then it is at most `1 / (D D') + k √(A B) √(n / (D D' v)) / 2`.
* `got`: and what try `n` brings from the link, whatever the agent does, is, in the mean over which pair it is, at most `gain · (1 / √(D D') + gain √(n / (D D' v)) / 2)`, `gain = k √(A B)`.

**Reading.** `gain = k √(A B)` is the most the right pair can bring in a try. To name it with a chance of a half more than by a blind guess takes `n ≥ D D' v / gain²` tries.

* For ONE place, there or not, `spread` gives `v / gain²`: what it takes to see any gain of that size. The slope of `BamdpShapeOfVariation` costs more than that by as much as `E[w²] E[r²]` is below `A B`.
* The price is the number of places the link could be, `D D'`, WHERE ALL PLACES SHARE ONE BUDGET, `|w|² ≤ A`, `|r|² ≤ B`. That is so when a departure costs its square, summed over the directions. Then a better rule of learning, critic or law of noise doesn't get below it. If instead each direction may go to its own bound at once, `A B` grows with the places and this bound has no `D D'` left: many can be tried in one go.
* What helps is in the formula: fewer places (what looking and using can be is not any weight), less noise (whatever the agent knows, its own draws first, isn't noise), or MORE SHOWN than the return: `G²` sums over all `d` numbers. This is a lower side, so it says only that fewer tries aren't ruled out then, and that the summed square of what is shown, over the noise and summed over the PLACES too, must come to the order of `D D'` for few to do.

## Limits

* The agent here draws no lots; one that does is a mixture of such, one for each outcome, and the bound goes over (by hand).
* A lower side only: nothing here says that this many are enough.
* Tries don't change what later tries are like: no body, no wear. A body only adds to what must be found, unless its places show more; then that is in `d`.
* Normal noise, known mean `m₀`.
* Not new in kind, from memory and not looked up: Pinsker's bound along an adaptive path, as for many-armed bandits.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory
open scoped NNReal
namespace Bamdp
namespace HowManyLives
open OwnForecast OwnMoves

variable {Z Θ d : Type*} [MeasurableSpace Z] [Fintype d] [Fintype Θ]

/-- What is done at try `m`, by what the tries before have shown. -/
structure Doer (Z d : Type*) [MeasurableSpace Z] where
  act : ∀ m, (Fin m → d → ℝ) → Z
  meas : ∀ m, Measurable (act m)

variable (D : Doer Z d) (v : ℝ≥0)

/-- What try `m` shows if the mean of `z` is `f z`. -/
noncomputable def shows (f : Z → d → ℝ) (mf : Measurable f) (m : ℕ) : Kernel (Unit × (Fin m → d → ℝ)) (d → ℝ) :=
  chance v (fun q => f (D.act m q.2)) (mf.comp ((D.meas m).comp measurable_snd))

instance (f : Z → d → ℝ) (mf : Measurable f) (m : ℕ) : IsMarkovKernel (shows D v f mf m) := by unfold shows; infer_instance

/-- The law of all that `n` tries show. -/
noncomputable def law (f : Z → d → ℝ) (mf : Measurable f) (n : ℕ) : Measure (Fin n → d → ℝ) := path (shows D v f mf) n ()

instance (f : Z → d → ℝ) (mf : Measurable f) (n : ℕ) : IsProbabilityMeasure (law D v f mf n) := by unfold law; infer_instance

variable {v}

/-- One hidden part beside none: by the squares of it, along the tries as they go WITHOUT it. -/
lemma apart (hv : v ≠ 0) {f f' : Z → d → ℝ} (mf : Measurable f) (mf' : Measurable f') {c : ℝ} (hc : ∀ z, len (f z - f' z) ≤ c) (n : ℕ) {T : (Fin n → d → ℝ) → ℝ} (mT : Measurable T) (T0 : ∀ o, 0 ≤ T o) (T1 : ∀ o, T o ≤ 1) :
    ∫ o, T o ∂law D v f' mf' n ≤ ∫ o, T o ∂law D v f mf n + √(∫ o, ∑ i : Fin n, OwnForecast.sq (f (D.act i (past i o)) - f' (D.act i (past i o))) / v ∂law D v f mf n) / 2 := by
  have v0 : (0 : ℝ) < v := by positivity
  have e : √(v : ℝ) ^ 2 = v := Real.sq_sqrt v.2
  let a : ∀ m, (Fin m → d → ℝ) → ℝ := fun m x => len (f (D.act m x) - f' (D.act m x)) / √(v : ℝ)
  have ma : ∀ m, Measurable (a m) := fun m => by
    have h1 := mf.comp (D.meas m)
    have h2 := mf'.comp (D.meas m)
    exact (len_meas fun i => ((measurable_pi_apply i).comp h1).sub ((measurable_pi_apply i).comp h2)).div_const _
  have key := path_nats (K := shows D v f mf) (K' := shows D v f' mf') (θ := ()) (θ' := ()) (a := a) ma (c := c / √(v : ℝ))
    (fun m x => div_nonneg (len_nonneg _) (Real.sqrt_nonneg _)) (fun m x => div_le_div_of_nonneg_right (hc _) (Real.sqrt_nonneg _))
    (fun m x => by
      unfold shows
      rw [chance_apply, chance_apply, div_pow, len_sq, e, div_div, mul_comm (v : ℝ)]
      exact balls _ _ hv) n
  have eq : (∫ o, ∑ i : Fin n, a i (past i o) ^ 2 ∂path (shows D v f mf) n ()) = ∫ o, ∑ i : Fin n, OwnForecast.sq (f (D.act i (past i o)) - f' (D.act i (past i o))) / v ∂law D v f mf n :=
    integral_congr_ae (.of_forall fun o => sum_congr rfl fun i _ => by simp only [a]; rw [div_pow, len_sq, e])
  rw [eq] at key
  set S := ∫ o, ∑ i : Fin n, OwnForecast.sq (f (D.act i (past i o)) - f' (D.act i (past i o))) / v ∂law D v f mf n
  have S0 : 0 ≤ S := integral_nonneg fun o => sum_nonneg fun i _ => div_nonneg (sq_nonneg' _) v0.le
  have h := one_step (P := law D v f mf n) (Q := law D v f' mf' n) (a := √S) (M := 1) (by rw [Real.sq_sqrt S0]; exact key) (Real.sqrt_nonneg _) mT T0 T1 zero_le_one
  have := (abs_le.1 h).1
  linarith

variable {m₀ : Z → d → ℝ} (mm : Measurable m₀) {g : Θ → Z → d → ℝ} (mg : ∀ θ, Measurable (g θ))

/-- **What no agent can beat.** -/
theorem spread (hv : v ≠ 0) {c G : ℝ} (hc : ∀ θ z, len (g θ z) ≤ c) (hG : ∀ z, ∑ θ, OwnForecast.sq (g θ z) ≤ Fintype.card Θ * G ^ 2) (n : ℕ) {T : Θ → (Fin n → d → ℝ) → ℝ} (mT : ∀ θ, Measurable (T θ)) (T0 : ∀ θ o, 0 ≤ T θ o) (T1 : ∀ θ o, T θ o ≤ 1) :
    ∑ θ, ∫ o, T θ o ∂law D v (m₀ + g θ) (mm.add (mg θ)) n ≤ ∑ θ, ∫ o, T θ o ∂law D v m₀ mm n + Fintype.card Θ * (√(n * G ^ 2 / v) / 2) := by
  have v0 : (0 : ℝ) < v := by positivity
  let s : Θ → (Fin n → d → ℝ) → ℝ := fun θ o => ∑ i : Fin n, OwnForecast.sq (g θ (D.act i (past i o))) / v
  have ms : ∀ θ, Measurable (s θ) := fun θ => Finset.measurable_sum _ fun i _ => by
    have h1 := (mg θ).comp ((D.meas i).comp (past_meas i))
    exact (sq_meas fun j => (measurable_pi_apply j).comp h1).div_const _
  have s0 : ∀ θ o, 0 ≤ s θ o := fun θ o => sum_nonneg fun i _ => div_nonneg (sq_nonneg' _) v0.le
  have is : ∀ θ, Integrable (s θ) (law D v m₀ mm n) := fun θ => tame (ms θ) (C := ∑ _i : Fin n, c ^ 2 / v) fun o => by
    rw [abs_of_nonneg (s0 θ o)]
    exact sum_le_sum fun i _ => div_le_div_of_nonneg_right (by rw [← len_sq]; exact pow_le_pow_left₀ (len_nonneg _) (hc _ _) 2) v0.le
  have one : ∀ θ, ∫ o, T θ o ∂law D v (m₀ + g θ) (mm.add (mg θ)) n ≤ ∫ o, T θ o ∂law D v m₀ mm n + √(∫ o, s θ o ∂law D v m₀ mm n) / 2 := fun θ => by
    have neg : ∀ z, m₀ z - (m₀ + g θ) z = -g θ z := fun z => by simp
    have sqn : ∀ x : d → ℝ, OwnForecast.sq (-x) = OwnForecast.sq x := fun x => by simp [OwnForecast.sq]
    have h := apart D hv mm (mm.add (mg θ)) (c := c) (fun z => by rw [neg]; have := hc θ z; rwa [← Real.sqrt_sq (len_nonneg (-g θ z)), len_sq, sqn, ← len_sq, Real.sqrt_sq (len_nonneg _)]) n (mT θ) (T0 θ) (T1 θ)
    simpa only [neg, sqn] using h
  have tot : ∑ θ, ∫ o, s θ o ∂law D v m₀ mm n ≤ Fintype.card Θ * (n * G ^ 2 / v) := by
    rw [← integral_finsetSum _ fun θ _ => is θ]
    refine (integral_mono (integrable_finsetSum _ fun θ _ => is θ) (integrable_const (Fintype.card Θ * (n * G ^ 2 / v))) fun o => ?_).trans (le_of_eq (by simp))
    change ∑ θ, ∑ i : Fin n, OwnForecast.sq (g θ (D.act i (past i o))) / v ≤ _
    rw [sum_comm]
    refine (sum_le_sum fun (i : Fin n) _ => (by rw [← sum_div]; exact div_le_div_of_nonneg_right (hG _) v0.le : ∑ θ, OwnForecast.sq (g θ (D.act i (past i o))) / (v : ℝ) ≤ Fintype.card Θ * G ^ 2 / v)).trans (le_of_eq ?_)
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  have cs : ∑ θ, √(∫ o, s θ o ∂law D v m₀ mm n) ≤ Fintype.card Θ * √(n * G ^ 2 / v) := by
    have I0 : ∀ θ, 0 ≤ ∫ o, s θ o ∂law D v m₀ mm n := fun θ => integral_nonneg (s0 θ)
    have h := sum_mul_sq_le_sq_mul_sq (univ : Finset Θ) (fun _ => (1 : ℝ)) fun θ => √(∫ o, s θ o ∂law D v m₀ mm n)
    simp only [Real.sq_sqrt (I0 _), one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one] at h
    refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    calc _ ≤ _ := h
      _ ≤ Fintype.card Θ * (Fintype.card Θ * (n * G ^ 2 / v)) := by gcongr
      _ = _ := by ring
  calc _ ≤ ∑ θ, (∫ o, T θ o ∂law D v m₀ mm n + √(∫ o, s θ o ∂law D v m₀ mm n) / 2) := sum_le_sum fun θ _ => one θ
    _ = ∑ θ, ∫ o, T θ o ∂law D v m₀ mm n + (∑ θ, √(∫ o, s θ o ∂law D v m₀ mm n)) / 2 := by rw [sum_add_distrib, sum_div]
    _ ≤ _ := by linarith

variable [MeasurableSpace Θ] [MeasurableSingletonClass Θ] [DecidableEq Θ] [Nonempty Θ]

/-- **To name the true one.** The chance, in the mean over which it is. -/
theorem named (hv : v ≠ 0) {c G : ℝ} (hc : ∀ θ z, len (g θ z) ≤ c) (hG : ∀ z, ∑ θ, OwnForecast.sq (g θ z) ≤ Fintype.card Θ * G ^ 2) (n : ℕ) {A : (Fin n → d → ℝ) → Θ} (mA : Measurable A) :
    (∑ θ, (law D v (m₀ + g θ) (mm.add (mg θ)) n).real (A ⁻¹' {θ})) / Fintype.card Θ ≤ 1 / Fintype.card Θ + √(n * G ^ 2 / v) / 2 := by
  have c0 : (0 : ℝ) < Fintype.card Θ := by exact_mod_cast Fintype.card_pos
  have mS : ∀ θ, MeasurableSet (A ⁻¹' {θ}) := fun θ => mA (measurableSet_singleton θ)
  have h := spread D mm mg hv hc hG n (T := fun θ => (A ⁻¹' {θ}).indicator fun _ => 1) (fun θ => measurable_const.indicator (mS θ))
    (fun θ o => Set.indicator_nonneg (fun _ _ => zero_le_one) o) (fun θ o => Set.indicator_le_self' (fun _ _ => zero_le_one) o)
  simp only [integral_indicator_const _ (mS _), smul_eq_mul, mul_one] at h
  have one : ∑ θ, (law D v m₀ mm n).real (A ⁻¹' {θ}) = 1 := by
    rw [← measureReal_biUnion_finset (fun a _ b _ hab => (Set.disjoint_singleton.2 hab).preimage A) (fun θ _ => mS θ)]
    have : (⋃ θ ∈ (univ : Finset Θ), A ⁻¹' {θ}) = Set.univ := by ext o; simp
    rw [this, probReal_univ]
  rw [one] at h
  rw [div_le_iff₀ c0, add_mul, one_div, inv_mul_cancel₀ c0.ne']
  linarith

/-! ## Which way to look goes with which way to use -/

variable {ι κ : Type*} [Fintype ι] [Fintype κ]

/-- How far to go in each way to look, and in each way to use. -/
abbrev Both (ι κ : Type*) [Fintype ι] [Fintype κ] (A B : ℝ) := {z : (ι → ℝ) × (κ → ℝ) // OwnForecast.sq z.1 ≤ A ∧ OwnForecast.sq z.2 ≤ B}

/-- What the pair `(i, j)` brings. -/
def brings (k : ℝ) {A B : ℝ} (p : ι × κ) (z : Both ι κ A B) : Unit → ℝ := fun _ => k * (z.1.1 p.1 * z.1.2 p.2)

lemma brings_sq (k : ℝ) {A B : ℝ} (p : ι × κ) (z : Both ι κ A B) : OwnForecast.sq (brings k p z) = k ^ 2 * (z.1.1 p.1 ^ 2 * z.1.2 p.2 ^ 2) := by
  simp [OwnForecast.sq, brings, dotProduct]; ring

lemma brings_sum (k : ℝ) {A B : ℝ} (z : Both ι κ A B) : ∑ p, OwnForecast.sq (brings k p z) = k ^ 2 * (OwnForecast.sq z.1.1 * OwnForecast.sq z.1.2) := by
  simp only [brings_sq, ← mul_sum, Fintype.sum_prod_type]
  congr 1
  simp only [← sum_mul, OwnForecast.sq, dotProduct, pow_two]

/-- **Among `D D'` places the link could be.** -/
theorem pairs [Nonempty ι] [Nonempty κ] [DecidableEq ι] [DecidableEq κ] [MeasurableSpace ι] [MeasurableSpace κ] [MeasurableSingletonClass ι] [MeasurableSingletonClass κ] {A B k : ℝ} (A0 : 0 ≤ A) (B0 : 0 ≤ B) (k0 : 0 ≤ k)
    (E : Doer (Both ι κ A B) Unit) (hv : v ≠ 0) {m₀ : Both ι κ A B → Unit → ℝ} (mm : Measurable m₀) (n : ℕ) {N : (Fin n → Unit → ℝ) → ι × κ} (mN : Measurable N) :
    ∃ mb : ∀ p : ι × κ, Measurable (brings (A := A) (B := B) k p),
      (∑ p, (law E v (m₀ + brings k p) (mm.add (mb p)) n).real (N ⁻¹' {p})) / (Fintype.card ι * Fintype.card κ) ≤ 1 / (Fintype.card ι * Fintype.card κ) + k * √(A * B) * √(n / (Fintype.card ι * Fintype.card κ * v)) / 2 := by
  have v0 : (0 : ℝ) < v := by positivity
  have mb : ∀ p : ι × κ, Measurable (brings (A := A) (B := B) k p) := fun p => by unfold brings; fun_prop
  refine ⟨mb, ?_⟩
  have i0 : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have j0 : (0 : ℝ) < Fintype.card κ := by exact_mod_cast Fintype.card_pos
  have cap : ∀ z : Both ι κ A B, k ^ 2 * (OwnForecast.sq z.1.1 * OwnForecast.sq z.1.2) ≤ k ^ 2 * (A * B) := fun z => mul_le_mul_of_nonneg_left (mul_le_mul z.2.1 z.2.2 (sq_nonneg' _) A0) (sq_nonneg _)
  have h := named (Θ := ι × κ) E mm mb hv (c := k * √(A * B)) (G := k * √(A * B / (Fintype.card ι * Fintype.card κ))) (fun p z => by
      refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
      rw [len_sq, mul_pow, Real.sq_sqrt (by positivity)]
      exact (single_le_sum (f := fun p => OwnForecast.sq (brings k p z)) (fun p _ => sq_nonneg' _) (mem_univ p)).trans ((brings_sum k z).le.trans (cap z)))
    (fun z => by
      rw [brings_sum, mul_pow, Real.sq_sqrt (by positivity), Fintype.card_prod]
      refine (cap z).trans (le_of_eq ?_)
      push_cast; field_simp) n mN
  have e : √(n * (k * √(A * B / (Fintype.card ι * Fintype.card κ))) ^ 2 / v) = k * √(A * B) * √(n / (Fintype.card ι * Fintype.card κ * v)) := by
    rw [mul_pow, Real.sq_sqrt (by positivity), mul_assoc, ← Real.sqrt_mul (by positivity), show (n : ℝ) * (k ^ 2 * (A * B / (Fintype.card ι * Fintype.card κ))) / v = k ^ 2 * (A * B * (n / (Fintype.card ι * Fintype.card κ * v))) by field_simp, Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq k0]
  rw [e, Fintype.card_prod] at h
  push_cast at h
  exact h

/-- **What any agent gets out of it.** The most that try `n` brings from the link, in the mean over where it is. -/
theorem got [Nonempty ι] [Nonempty κ] {A B k : ℝ} (A0 : 0 < A) (B0 : 0 < B) (k0 : 0 ≤ k)
    (E : Doer (Both ι κ A B) Unit) (hv : v ≠ 0) {m₀ : Both ι κ A B → Unit → ℝ} (mm : Measurable m₀) (n : ℕ) (mb : ∀ p : ι × κ, Measurable (brings (A := A) (B := B) k p)) :
    (∑ p, ∫ o, k * |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| ∂law E v (m₀ + brings k p) (mm.add (mb p)) n) / (Fintype.card ι * Fintype.card κ)
      ≤ k * √(A * B) * (1 / √(Fintype.card ι * Fintype.card κ) + k * √(A * B) * √(n / (Fintype.card ι * Fintype.card κ * v)) / 2) := by
  have v0 : (0 : ℝ) < v := by positivity
  have i0 : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have j0 : (0 : ℝ) < Fintype.card κ := by exact_mod_cast Fintype.card_pos
  set N : ℝ := Fintype.card ι * Fintype.card κ with hN
  have N0 : 0 < N := mul_pos i0 j0
  have r0 : 0 < √(A * B) := Real.sqrt_pos.2 (mul_pos A0 B0)
  have cap : ∀ z : Both ι κ A B, OwnForecast.sq z.1.1 * OwnForecast.sq z.1.2 ≤ A * B := fun z => mul_le_mul z.2.1 z.2.2 (sq_nonneg' _) A0.le
  have all : ∀ z : Both ι κ A B, ∑ p : ι × κ, (z.1.1 p.1 * z.1.2 p.2) ^ 2 = OwnForecast.sq z.1.1 * OwnForecast.sq z.1.2 := fun z => by
    have := brings_sum (A := A) (B := B) 1 z
    simpa [brings_sq, mul_pow] using this
  have one : ∀ (z : Both ι κ A B) (p : ι × κ), |z.1.1 p.1 * z.1.2 p.2| ≤ √(A * B) := fun z p => by
    refine Real.abs_le_sqrt (((single_le_sum (f := fun p : ι × κ => (z.1.1 p.1 * z.1.2 p.2) ^ 2) (fun p _ => sq_nonneg _) (mem_univ p)).trans (all z).le).trans (cap z))
  have root : ∀ z : Both ι κ A B, ∑ p : ι × κ, |z.1.1 p.1 * z.1.2 p.2| ≤ √N * √(A * B) := fun z => by
    have h := sum_mul_sq_le_sq_mul_sq (univ : Finset (ι × κ)) (fun _ => (1 : ℝ)) fun p => |z.1.1 p.1 * z.1.2 p.2|
    simp only [sq_abs, one_mul, one_pow, sum_const, card_univ, nsmul_eq_mul, mul_one, all, Fintype.card_prod] at h
    push_cast at h
    rw [← Real.sqrt_mul N0.le]
    exact Real.le_sqrt_of_sq_le (h.trans (mul_le_mul_of_nonneg_left (cap z) N0.le))
  have mT : ∀ p : ι × κ, Measurable fun o => |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B) := fun p => by
    have : Measurable fun z : Both ι κ A B => |z.1.1 p.1 * z.1.2 p.2| / √(A * B) := by
      have h : Measurable fun z : Both ι κ A B => z.1.1 p.1 * z.1.2 p.2 := by fun_prop
      exact (continuous_abs.measurable.comp h).div_const _
    exact this.comp (E.meas n)
  have T0 : ∀ (p : ι × κ) o, 0 ≤ |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B) := fun p o => by positivity
  have T1 : ∀ (p : ι × κ) o, |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B) ≤ 1 := fun p o => (div_le_one r0).2 (one _ p)
  have h := spread (Θ := ι × κ) E mm mb hv (c := k * √(A * B)) (G := k * √(A * B / N)) (fun p z => by
      refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
      rw [len_sq, brings_sq, mul_pow, Real.sq_sqrt (by positivity), ← mul_pow]
      refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg _)
      rw [← sq_abs, ← Real.sq_sqrt (mul_pos A0 B0).le]
      exact pow_le_pow_left₀ (abs_nonneg _) (one z p) 2)
    (fun z => by
      rw [brings_sum, mul_pow, Real.sq_sqrt (by positivity), Fintype.card_prod]
      refine (mul_le_mul_of_nonneg_left (cap z) (sq_nonneg k)).trans (le_of_eq ?_)
      push_cast; rw [← hN]; field_simp) n mT T0 T1
  have e : √(n * (k * √(A * B / N)) ^ 2 / v) = k * √(A * B) * √(n / (N * v)) := by
    rw [mul_pow, Real.sq_sqrt (by positivity), mul_assoc, ← Real.sqrt_mul (by positivity), show (n : ℝ) * (k ^ 2 * (A * B / N)) / v = k ^ 2 * (A * B * (n / (N * v))) by field_simp, Real.sqrt_mul (sq_nonneg k), Real.sqrt_sq k0]
  have blind : ∑ p : ι × κ, ∫ o, |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B) ∂law E v m₀ mm n ≤ √N := by
    have it : ∀ p : ι × κ, Integrable (fun o => |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B)) (law E v m₀ mm n) := fun p => tame (mT p) (C := 1) fun o => by rw [abs_of_nonneg (T0 p o)]; exact T1 p o
    rw [← integral_finsetSum _ fun p _ => it p]
    refine (integral_mono (integrable_finsetSum _ fun p _ => it p) (integrable_const √N) fun o => ?_).trans (le_of_eq (by simp))
    change ∑ p : ι × κ, |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B) ≤ √N
    rw [← sum_div, div_le_iff₀ r0]; exact root _
  rw [e, Fintype.card_prod] at h
  push_cast at h
  rw [← hN] at h
  have sc : ∑ p : ι × κ, ∫ o, k * |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| ∂law E v (m₀ + brings k p) (mm.add (mb p)) n
      = k * √(A * B) * ∑ p : ι × κ, ∫ o, |(E.act n o).1.1 p.1 * (E.act n o).1.2 p.2| / √(A * B) ∂law E v (m₀ + brings k p) (mm.add (mb p)) n := by
    rw [mul_sum]
    refine sum_congr rfl fun p _ => ?_
    rw [← integral_const_mul]
    exact integral_congr_ae (.of_forall fun o => by field_simp)
  rw [sc, mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [div_le_iff₀ N0, add_mul, one_div, show (√N)⁻¹ * N = √N by nth_rw 2 [← Real.mul_self_sqrt N0.le]; field_simp]
  linarith

end HowManyLives
end Bamdp
#print axioms Bamdp.HowManyLives.spread
#print axioms Bamdp.HowManyLives.named
#print axioms Bamdp.HowManyLives.pairs
#print axioms Bamdp.HowManyLives.got
