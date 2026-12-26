import Mathlib.MeasureTheory.Integral.Bochner.ContinuousLinearMap
import Mathlib.LinearAlgebra.Dual.Lemmas
import Mathlib.Topology.Algebra.Module.FiniteDimension
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Logic.Equiv.Basic
import Mathlib.Tactic


/-!
# What there is to practise in the long run, and what a life's own spread shows of it

`x t` is the state, with the pay so far as one of its numbers. A want `w` is a linear form on it. Over `m` acts it is worth the mean of what it changes by an act. Nothing is assumed of the ways of acting: `μ π` is any law of lives.

**1. What stays in a range.**
* `collapse`: two wants whose difference stays in a range `R` are worth the same to within `R / m`, to every way.
* `best_for_the_other`: the best way for one is then within `R / m` of the best for the other, if all start alike; not twice that. `collapse_tight`: both are reached, by a way that ends at the far end of the range against one that doesn't.

**2. How many things there are.** `D i m` is the mean net change of way `i` over `m` acts.
* `idle_iff`, `how_many`: the wants that are worth nothing in the long run are those that are nothing on every speed that can be kept up. What is left has as many numbers as there are independent speeds of that kind.
* `slow_is_idle`: unbounded isn't enough. `range_or_speed`, `idle_is_bounded`: it is, if what was gone once can be gone again at a bounded cost.

**3. The draw** `m ~ N(0, C⁻¹ M C⁻¹)`, `C = short`, `M = long`.
* `comes_back_small`, `drift_large`: a range `R` reads at most `R²` over the mean length, a drift `v` at least `v²` times the length.
* `draw_along`: that carries over to the draw whatever matrix stands in the place of `C⁻¹`.
* `every_basis`, `only_the_inverse`: with `C⁻¹` the draw is the same in every basis, and nothing else made of `C` alone does that.
* `quietest`: and among wants that differ by what came back it gives the one that wavers least from act to act.
* `at_most_length`, `steady_is_full`: against one act's spread the reading is at most the length, and a range crossed once at a steady pace reaches that as well as a way without end does.

**4. What it can't see.** `not_gone_not_seen`: a direction gone forth and back reads nothing, whatever lies along it. `once_gone`: one episode that went is seen from then on, its share falling as one over the acts lived.

What it does not say.
* The reading tells how far a direction was gone in an episode, not whether it has an end, and not what it pays.
* The number of independent speeds isn't the number of best ways: with two there is a circle of wants, and as many best ways as the speeds that can be kept up have corners.
* Not new: telescoping sums, the span of the reachable mean rates, superadditive growth, equivariance.
-/

set_option linter.unusedSectionVars false
namespace Bamdp
namespace Endless
open Finset Matrix MeasureTheory

section Collapse
variable {Ω Way E : Type*} [MeasurableSpace Ω] [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- What the want `w` is worth over `m` acts to a way of acting: the mean, over its lives, of what `w` changes by an act. -/
noncomputable def worth (x : ℕ → Ω → E) (μ : Measure Ω) (m : ℕ) (w : E →L[ℝ] ℝ) : ℝ := ∫ ω, (∑ t ∈ range m, w (x (t + 1) ω - x t ω)) / m ∂μ

/-- Only the ends count. -/
lemma worth_eq (x : ℕ → Ω → E) (μ : Measure Ω) (hx : ∀ t, Integrable (x t) μ) (m : ℕ) (w : E →L[ℝ] ℝ) :
    worth x μ m w = ((∫ ω, w (x m ω) ∂μ) - ∫ ω, w (x 0 ω) ∂μ) / m := by
  have : ∀ ω, ∑ t ∈ range m, w (x (t + 1) ω - x t ω) = w (x m ω) - w (x 0 ω) := fun ω => by
    simp_rw [map_sub]; exact sum_range_sub (fun t => w (x t ω)) m
  simp_rw [worth, this, integral_div]
  rw [integral_sub (w.integrable_comp (hx m)) (w.integrable_comp (hx 0))]

/-- **A want along what stays in a range is worth next to nothing**, to every way of acting. -/
theorem collapse (x : ℕ → Ω → E) (μ : Measure Ω) [IsProbabilityMeasure μ] (hx : ∀ t, Integrable (x t) μ) (m : ℕ) (w w' : E →L[ℝ] ℝ) {R : ℝ}
    (stays : ∀ ω, |(w - w') (x m ω - x 0 ω)| ≤ R) : |worth x μ m w - worth x μ m w'| ≤ R / m := by
  have e : worth x μ m w - worth x μ m w' = (∫ ω, (w - w') (x m ω - x 0 ω) ∂μ) / m := by
    rw [worth_eq x μ hx, worth_eq x μ hx, ← sub_div]
    congr 1
    simp_rw [map_sub]
    rw [integral_sub ((w - w').integrable_comp (hx m)) ((w - w').integrable_comp (hx 0))]
    simp_rw [show ∀ v, (w - w') v = w v - w' v from fun _ => rfl]
    rw [integral_sub (w.integrable_comp (hx m)) (w'.integrable_comp (hx m)), integral_sub (w.integrable_comp (hx 0)) (w'.integrable_comp (hx 0))]
    ring
  rw [e, abs_div, Nat.abs_cast]
  gcongr
  have := norm_integral_le_of_norm_le_const (μ := μ) (f := fun ω => (w - w') (x m ω - x 0 ω)) (C := R) (ae_of_all _ stays)
  simpa using this

/-- **The best way for one is within `R / m` of the best for the other**, not twice that, if all start alike. `μ π` is the law of the lives under the way `π`, which may read all of its past. -/
theorem best_for_the_other (x : ℕ → Ω → E) (μ : Way → Measure Ω) [∀ π, IsProbabilityMeasure (μ π)] (hx : ∀ π t, Integrable (x t) (μ π)) (m : ℕ) (w w' : E →L[ℝ] ℝ) {l R : ℝ}
    (stays : ∀ ω, l ≤ (w - w') (x m ω) ∧ (w - w') (x m ω) ≤ l + R) (start : ∀ π π', ∫ ω, (w - w') (x 0 ω) ∂μ π = ∫ ω, (w - w') (x 0 ω) ∂μ π')
    {π' : Way} (best : ∀ π, worth x (μ π) m w' ≤ worth x (μ π') m w') (π : Way) : worth x (μ π) m w - worth x (μ π') m w ≤ R / m := by
  have e : ∀ π, worth x (μ π) m w = worth x (μ π) m w' + ((∫ ω, (w - w') (x m ω) ∂μ π) - ∫ ω, (w - w') (x 0 ω) ∂μ π) / m := fun π => by
    rw [worth_eq x _ (hx π), worth_eq x _ (hx π)]
    simp_rw [show ∀ v, (w - w') v = w v - w' v from fun _ => rfl]
    rw [integral_sub (w.integrable_comp (hx π m)) (w'.integrable_comp (hx π m)), integral_sub (w.integrable_comp (hx π 0)) (w'.integrable_comp (hx π 0))]
    ring
  have hi : ∫ ω, (w - w') (x m ω) ∂μ π ≤ l + R := by
    simpa using integral_mono ((w - w').integrable_comp (hx π m)) (integrable_const (l + R)) fun ω => (stays ω).2
  have lo : l ≤ ∫ ω, (w - w') (x m ω) ∂μ π' := by
    simpa using integral_mono (integrable_const l) ((w - w').integrable_comp (hx π' m)) fun ω => (stays ω).1
  have : ((∫ ω, (w - w') (x m ω) ∂μ π) - ∫ ω, (w - w') (x 0 ω) ∂μ π) / m - ((∫ ω, (w - w') (x m ω) ∂μ π') - ∫ ω, (w - w') (x 0 ω) ∂μ π') / m ≤ R / m := by
    rw [← sub_div, start π π']; gcongr; linarith
  rw [e π, e π']; linarith [best π]

/-- **Both are reached**: two ways, one that goes to the far end of the range and one that stays. Against the want that is nothing, both are best. -/
theorem collapse_tight {R : ℝ} (hR : 0 ≤ R) : ∃ (x : ℕ → Bool → ℝ) (w : ℝ →L[ℝ] ℝ), (∀ t ω, 0 ≤ w (x t ω) ∧ w (x t ω) ≤ R) ∧ (∀ ω, x 0 ω = 0) ∧
    ∀ m : ℕ, 1 ≤ m → worth x (Measure.dirac true) m w = R / m ∧ worth x (Measure.dirac true) m w - worth x (Measure.dirac false) m w = R / m := by
  refine ⟨fun t ω => if ω ∧ 1 ≤ t then R else 0, .id ℝ ℝ, fun t ω => ?_, by simp, fun m hm => ?_⟩
  · simp only [ContinuousLinearMap.id_apply]; split_ifs <;> simp [hR]
  · rw [worth_eq _ _ fun t => .of_finite, worth_eq _ _ fun t => .of_finite]; simp [hm]
end Collapse

section Quotient
variable {ι E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {D : ι → ℕ → E}

/-- `D i m` is the mean net change of the way `i` over `m` acts, so `w (D i m) / m` is what `w` is worth to it. Idle: worth nothing in the long run, to any way. -/
def Idle (D : ι → ℕ → E) : Submodule ℝ (Module.Dual ℝ E) where
  carrier := {w | ∀ ε > 0, ∃ M : ℕ, ∀ m ≥ M, ∀ i, |w (D i m)| ≤ ε * m}
  zero_mem' := fun ε hε => ⟨0, fun m _ i => by simp; positivity⟩
  add_mem' := fun {a b} ha hb ε hε => by
    obtain ⟨M, hM⟩ := ha (ε / 2) (by positivity)
    obtain ⟨N, hN⟩ := hb (ε / 2) (by positivity)
    refine ⟨max M N, fun m hm i => ?_⟩
    have h1 := hM m (le_trans (le_max_left _ _) hm) i
    have h2 := hN m (le_trans (le_max_right _ _) hm) i
    rw [LinearMap.add_apply]; linarith [abs_add_le (a (D i m)) (b (D i m))]
  smul_mem' := fun c a ha ε hε => by
    obtain ⟨M, hM⟩ := ha (ε / (|c| + 1)) (by positivity)
    refine ⟨M, fun m hm i => ?_⟩
    rw [LinearMap.smul_apply, smul_eq_mul, abs_mul]
    calc |c| * |a (D i m)| ≤ (|c| + 1) * (ε / (|c| + 1) * m) := mul_le_mul (by linarith) (hM m hm i) (abs_nonneg _) (by positivity)
      _ = ε * m := by field_simp

/-- A speed that can be kept up: over stretches as long as one likes some way goes at it, as nearly as one likes. -/
def Kept (D : ι → ℕ → E) : Set E := {v | ∀ ε > 0, ∀ M : ℕ, ∃ m ≥ M, 0 < m ∧ ∃ i, ‖(m : ℝ)⁻¹ • D i m - v‖ ≤ ε}

/-- **A want is worth nothing in the long run just if it is nothing on every speed that can be kept up.** `K` bounds what one act can change. -/
theorem idle_iff [FiniteDimensional ℝ E] {K : ℝ} (hK : ∀ i m, ‖D i m‖ ≤ K * m) (w : Module.Dual ℝ E) : w ∈ Idle D ↔ ∀ v ∈ Kept D, w v = 0 := by
  have hw : Continuous w := w.continuous_of_finiteDimensional
  constructor
  · intro h v hv
    by_contra h0
    have pos : 0 < |w v| := abs_pos.2 h0
    obtain ⟨M, hM⟩ := h (|w v| / 4) (by positivity)
    obtain ⟨δ, hδ, near⟩ := Metric.continuous_iff.1 hw v (|w v| / 4) (by positivity)
    obtain ⟨m, hm, m0, i, hi⟩ := hv (δ / 2) (by positivity) M
    have a := near ((m : ℝ)⁻¹ • D i m) (by rw [dist_eq_norm]; linarith)
    rw [Real.dist_eq, map_smul, smul_eq_mul] at a
    have m0' : (0:ℝ) < m := by exact_mod_cast m0
    have b : |(m : ℝ)⁻¹ * w (D i m)| ≤ |w v| / 4 := by
      rw [abs_mul, abs_of_pos (inv_pos.2 m0'), inv_mul_le_iff₀ m0']; linarith [hM m hm i]
    have c := abs_sub_abs_le_abs_sub (w v) ((m : ℝ)⁻¹ * w (D i m))
    rw [abs_sub_comm] at c; linarith
  · intro h
    by_contra hn
    simp only [Idle, Submodule.mem_mk, AddSubmonoid.mem_mk, AddSubsemigroup.mem_mk, Set.mem_setOf_eq, not_forall, not_exists, not_le] at hn
    obtain ⟨ε, hε, hn⟩ := hn
    choose m hm i hi using fun M : ℕ => hn (M + 1)
    have m0 : ∀ M, (0:ℝ) < m M := fun M => by exact_mod_cast (by have := hm M; omega : 0 < m M)
    let u : ℕ → E := fun M => (m M : ℝ)⁻¹ • D (i M) (m M)
    have hu : ∀ M, u M ∈ Metric.closedBall (0:E) K := fun M => by
      rw [mem_closedBall_zero_iff, norm_smul, norm_inv, Real.norm_of_nonneg (m0 M).le, inv_mul_le_iff₀ (m0 M)]
      linarith [hK (i M) (m M)]
    have := FiniteDimensional.proper ℝ E
    obtain ⟨v, -, φ, hφ, lim⟩ := (isCompact_closedBall (0:E) K).tendsto_subseq hu
    have kept : v ∈ Kept D := fun δ hδ M => by
      obtain ⟨N, hN⟩ := Metric.tendsto_atTop.1 lim δ hδ
      have h1 := hN (max N M) (le_max_left _ _)
      have h2 := hφ.id_le (max N M)
      have h3 := hm (φ (max N M))
      have h4 := le_max_right N M
      simp only [id] at h2
      exact ⟨m (φ (max N M)), by omega, by omega, i (φ (max N M)), by rw [← dist_eq_norm]; exact h1.le⟩
    have big : ∀ M, ε ≤ |w (u M)| := fun M => by
      simp only [u]
      rw [map_smul, smul_eq_mul, abs_mul, abs_of_pos (inv_pos.2 (m0 M)), le_inv_mul_iff₀ (m0 M)]; linarith [hi M]
    have : ε ≤ |w v| := ge_of_tendsto' ((hw.abs.tendsto v).comp lim) fun M => big _
    rw [h v kept, abs_zero] at this; linarith

/-- **How many numbers of a want count in the long run**: as many as there are independent speeds that can be kept up. -/
theorem how_many [FiniteDimensional ℝ E] {K : ℝ} (hK : ∀ i m, ‖D i m‖ ≤ K * m) : Module.finrank ℝ (Module.Dual ℝ E ⧸ Idle D) = Module.finrank ℝ (Submodule.span ℝ (Kept D)) := by
  have e : Idle D = (Submodule.span ℝ (Kept D)).dualAnnihilator := by
    ext w
    rw [idle_iff hK, Submodule.mem_dualAnnihilator]
    refine ⟨fun h v hv => ?_, fun h v hv => h v (Submodule.subset_span hv)⟩
    exact (Submodule.span_le (p := LinearMap.ker w)).2 (fun v hv => h v hv) hv
  have a := Subspace.finrank_add_finrank_dualAnnihilator_eq (Submodule.span ℝ (Kept D))
  have b := Submodule.finrank_quotient_add_finrank (Idle D)
  rw [Subspace.dual_finrank_eq] at b
  rw [e] at b ⊢; omega

/-- **Without end isn't enough**: what goes on for ever, but ever slower, is idle too. -/
theorem slow_is_idle : (∀ R : ℝ, ∃ m : ℕ, R < (LinearMap.id : ℝ →ₗ[ℝ] ℝ) (√m)) ∧ LinearMap.id ∈ Idle fun (_ : Unit) (m : ℕ) => √(m:ℝ) := by
  refine ⟨fun R => ?_, fun ε hε => ?_⟩
  · obtain ⟨m, hm⟩ := exists_nat_gt ((|R| + 1) ^ 2)
    exact ⟨m, lt_of_le_of_lt (le_abs_self R) (lt_of_lt_of_le (lt_add_one _) (Real.le_sqrt_of_sq_le hm.le))⟩
  · obtain ⟨M, hM⟩ := exists_nat_gt ((1 / ε) ^ 2)
    refine ⟨M, fun m hm _ => ?_⟩
    have : 1 / ε ≤ √m := Real.le_sqrt_of_sq_le (hM.le.trans (by exact_mod_cast hm))
    rw [LinearMap.id_apply, abs_of_nonneg (Real.sqrt_nonneg _)]
    rw [div_le_iff₀ hε] at this
    nlinarith [Real.mul_self_sqrt (Nat.cast_nonneg (α := ℝ) m), Real.sqrt_nonneg (m:ℝ)]

/-- **If what was gone once can be gone again**, at a cost of `c` for getting back to where it can start, there is nothing between: `w` stays under `c` for all ways and lengths, or grows at some speed for ever. -/
theorem range_or_speed (w : Module.Dual ℝ E) {c : ℝ} (hc : 0 ≤ c) (h0 : ∀ i, D i 0 = 0) (again : ∀ i j m n, ∃ k, w (D i m) + w (D j n) - c ≤ w (D k (m + n))) :
    (∀ i m, w (D i m) ≤ c) ∨ ∃ ε > 0, ∃ m : ℕ, 0 < m ∧ ∀ n : ℕ, 1 ≤ n → ∃ k, ε * (n * m : ℕ) ≤ w (D k (n * m)) := by
  by_cases h : ∀ i m, w (D i m) ≤ c
  · exact .inl h
  push Not at h
  obtain ⟨i, m, h⟩ := h
  have m0 : 0 < m := Nat.pos_of_ne_zero fun e => by rw [e, h0, map_zero] at h; linarith
  have m0' : (0:ℝ) < m := by exact_mod_cast m0
  refine .inr ⟨(w (D i m) - c) / m, div_pos (by linarith) m0', m, m0, fun n hn => ?_⟩
  have : ∃ k, n * (w (D i m) - c) + c ≤ w (D k (n * m)) := by
    induction n, hn using Nat.le_induction with
    | base => exact ⟨i, by simp⟩
    | succ n _ ih =>
      obtain ⟨k, hk⟩ := ih
      obtain ⟨k', hk'⟩ := again k i (n * m) m
      refine ⟨k', ?_⟩
      rw [add_mul n 1 m, one_mul]; push_cast; linarith
  obtain ⟨k, hk⟩ := this
  refine ⟨k, le_trans (le_of_eq ?_) (le_trans (le_add_of_nonneg_right hc) hk)⟩
  push_cast; field_simp

/-- So then, and only by that, idle is the same as bounded. -/
theorem idle_is_bounded (w : Module.Dual ℝ E) {c : ℝ} (hc : 0 ≤ c) (h0 : ∀ i, D i 0 = 0) (again : ∀ i j m n, ∃ k, w (D i m) + w (D j n) - c ≤ w (D k (m + n)))
    (again' : ∀ i j m n, ∃ k, -w (D i m) + -w (D j n) - c ≤ -w (D k (m + n))) : w ∈ Idle D ↔ ∀ i m, |w (D i m)| ≤ c := by
  constructor
  · intro h
    have key : ∀ u : Module.Dual ℝ E, u ∈ Idle D → (∀ i j m n, ∃ k, u (D i m) + u (D j n) - c ≤ u (D k (m + n))) → ∀ i m, u (D i m) ≤ c := fun u hu ha => by
      refine (range_or_speed u hc h0 ha).resolve_right fun ⟨ε, hε, m, m0, H⟩ => ?_
      obtain ⟨M, hM⟩ := hu (ε / 2) (by positivity)
      obtain ⟨k, hk⟩ := H (M + 1) (by omega)
      have h1 := (le_abs_self _).trans (hM ((M + 1) * m) (by nlinarith) k)
      have : (0:ℝ) < ((M + 1) * m : ℕ) := by exact_mod_cast Nat.mul_pos (by omega) m0
      nlinarith
    exact fun i m => abs_le.2 ⟨by have := key (-w) ((Idle D).neg_mem h) (by simpa using again') i m; simp at this; linarith, key w h again i m⟩
  · intro h ε hε
    obtain ⟨M, hM⟩ := exists_nat_gt (c / ε)
    refine ⟨M, fun m hm i => (h i m).trans ?_⟩
    rw [div_lt_iff₀ hε] at hM
    have : (M:ℝ) ≤ m := by exact_mod_cast hm
    nlinarith
end Quotient

section Draw
variable {k J : Type*} [Fintype k] [DecidableEq k]

/-- One act's second moment: `x j t` is the change by act `t` of episode `j`, `T j` its length. -/
noncomputable def short (e : Finset J) (T : J → ℕ) (x : J → ℕ → k → ℝ) : Matrix k k ℝ := (∑ j ∈ e, (T j : ℝ))⁻¹ • ∑ j ∈ e, ∑ t ∈ range (T j), vecMulVec (x j t) (x j t)

/-- That of an episode's whole change, by act. -/
noncomputable def long (e : Finset J) (T : J → ℕ) (x : J → ℕ → k → ℝ) : Matrix k k ℝ :=
  (∑ j ∈ e, (T j : ℝ))⁻¹ • ∑ j ∈ e, vecMulVec (∑ t ∈ range (T j), x j t) (∑ t ∈ range (T j), x j t)

variable {e : Finset J} {T : J → ℕ} {x : J → ℕ → k → ℝ}

lemma vec_sq (b s : k → ℝ) : b ⬝ᵥ vecMulVec s s *ᵥ b = (b ⬝ᵥ s) ^ 2 := by
  rw [vecMulVec_mulVec, dotProduct_smul, dotProduct_comm s b, sq]; rfl

lemma long_form (b : k → ℝ) : b ⬝ᵥ long e T x *ᵥ b = (∑ j ∈ e, (∑ t ∈ range (T j), b ⬝ᵥ x j t) ^ 2) / ∑ j ∈ e, (T j : ℝ) := by
  rw [long, smul_mulVec, dotProduct_smul, sum_mulVec, dotProduct_sum, smul_eq_mul, div_eq_inv_mul]
  simp_rw [vec_sq, dotProduct_sum]

lemma short_form (b : k → ℝ) : b ⬝ᵥ short e T x *ᵥ b = (∑ j ∈ e, ∑ t ∈ range (T j), (b ⬝ᵥ x j t) ^ 2) / ∑ j ∈ e, (T j : ℝ) := by
  rw [short, smul_mulVec, dotProduct_smul, sum_mulVec, dotProduct_sum, smul_eq_mul, div_eq_inv_mul]
  simp_rw [sum_mulVec, dotProduct_sum, vec_sq]

/-- **What the draw puts along `b`**, for any matrix `A` in the place of `C⁻¹`: read where `A` sends to `b`, it is the lived spread along `b` itself. So a direction that came back gets nothing whatever `A` is. -/
theorem draw_along (A M : Matrix k k ℝ) (y : k → ℝ) : y ⬝ᵥ (A * M * Aᵀ) *ᵥ y = (Aᵀ *ᵥ y) ⬝ᵥ M *ᵥ (Aᵀ *ᵥ y) := by
  rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, mulVec_transpose]

/-- With `C⁻¹`: read on `C b`. -/
theorem draw_along_inv {C : Matrix k k ℝ} (hC : C.PosDef) (M : Matrix k k ℝ) (b : k → ℝ) : (C *ᵥ b) ⬝ᵥ (C⁻¹ * M * C⁻¹) *ᵥ (C *ᵥ b) = b ⬝ᵥ M *ᵥ b := by
  have s : Cᵀ = C := hC.isHermitian
  have u : IsUnit C.det := (Matrix.isUnit_iff_isUnit_det C).1 hC.isUnit
  have h := draw_along C⁻¹ M (C *ᵥ b)
  rwa [transpose_nonsing_inv, s, show C⁻¹ *ᵥ C *ᵥ b = b by rw [mulVec_mulVec, nonsing_inv_mul _ u, one_mulVec]] at h

/-- **In a range `R`: at most `R²` over the mean length.** -/
theorem comes_back_small (b : k → ℝ) {R : ℝ} (h : ∀ j ∈ e, |∑ t ∈ range (T j), b ⬝ᵥ x j t| ≤ R) : b ⬝ᵥ long e T x *ᵥ b ≤ #e * R ^ 2 / ∑ j ∈ e, (T j : ℝ) := by
  rw [long_form]; gcongr
  calc _ ≤ ∑ j ∈ e, R ^ 2 := sum_le_sum fun j hj => sq_le_sq' (abs_le.1 (h j hj)).1 (abs_le.1 (h j hj)).2
    _ = _ := by simp

/-- **With a drift: at least its square times the length.** -/
theorem drift_large (b : k → ℝ) {v L : ℝ} (hv : 0 ≤ v) (hL : ∀ j ∈ e, L ≤ T j) (pos : 0 < ∑ j ∈ e, (T j : ℝ)) (h : ∀ j ∈ e, v * T j ≤ |∑ t ∈ range (T j), b ⬝ᵥ x j t|) :
    v ^ 2 * L ≤ b ⬝ᵥ long e T x *ᵥ b := by
  rw [long_form, le_div_iff₀ pos, mul_sum]
  refine sum_le_sum fun j hj => ?_
  rw [← sq_abs (∑ t ∈ range (T j), b ⬝ᵥ x j t)]
  calc v ^ 2 * L * T j ≤ v ^ 2 * T j * T j := by gcongr; exact hL j hj
    _ = (v * T j) ^ 2 := by ring
    _ ≤ _ := pow_le_pow_left₀ (by positivity) (h j hj) 2

/-- **Against one act's spread it is never over the length**, and any steady episode reaches that, one that crosses a range once and stops as well as one that could go on. -/
theorem at_most_length (b : k → ℝ) {L : ℝ} (hL : ∀ j ∈ e, (T j : ℝ) ≤ L) : b ⬝ᵥ long e T x *ᵥ b ≤ L * (b ⬝ᵥ short e T x *ᵥ b) := by
  rw [long_form, short_form, mul_div_assoc']; gcongr
  rw [mul_sum]
  refine sum_le_sum fun j hj => ?_
  have := sum_mul_sq_le_sq_mul_sq (range (T j)) (fun _ => (1:ℝ)) fun t => b ⬝ᵥ x j t
  simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at this
  exact this.trans (mul_le_mul_of_nonneg_right (hL j hj) (sum_nonneg fun _ _ => sq_nonneg _))

theorem steady_is_full (b : k → ℝ) {L : ℕ} (hL : ∀ j ∈ e, T j = L) (v : J → ℝ) (h : ∀ j ∈ e, ∀ t < L, b ⬝ᵥ x j t = v j) : b ⬝ᵥ long e T x *ᵥ b = L * (b ⬝ᵥ short e T x *ᵥ b) := by
  rw [long_form, short_form, mul_div_assoc', mul_sum]
  congr 1
  refine sum_congr rfl fun j hj => ?_
  have a : ∑ t ∈ range L, b ⬝ᵥ x j t = L * v j := by rw [sum_congr rfl fun t ht => h j hj t (mem_range.1 ht)]; simp
  have c : ∑ t ∈ range L, (b ⬝ᵥ x j t) ^ 2 = L * v j ^ 2 := by rw [sum_congr rfl fun t ht => congrArg (· ^ 2) (h j hj t (mem_range.1 ht))]; simp
  rw [hL j hj, a, c]; ring

/-- **The same in every basis.** Changes written as `P x`: the drawn want reads every change as before. -/
theorem every_basis (P C M : Matrix k k ℝ) (hP : IsUnit P.det) : (P * C * Pᵀ)⁻¹ * (P * M * Pᵀ) * (P * C * Pᵀ)⁻¹ = P⁻¹ᵀ * (C⁻¹ * M * C⁻¹) * P⁻¹ := by
  have hP' : IsUnit Pᵀ.det := by rwa [det_transpose]
  rw [Matrix.mul_inv_rev, Matrix.mul_inv_rev, transpose_nonsing_inv]
  calc _ = Pᵀ⁻¹ * (C⁻¹ * (P⁻¹ * P) * M * (Pᵀ * Pᵀ⁻¹) * C⁻¹) * P⁻¹ := by simp only [Matrix.mul_assoc]
    _ = _ := by rw [nonsing_inv_mul _ hP, mul_nonsing_inv _ hP', Matrix.mul_one, Matrix.mul_one]

/-- **And nothing but `C⁻¹` is**, up to one number, of all matrices made from `C` alone. -/
theorem only_the_inverse (A : Matrix k k ℝ → Matrix k k ℝ) (same : ∀ P C : Matrix k k ℝ, IsUnit P.det → A (P * C * Pᵀ) = P⁻¹ᵀ * A C * P⁻¹) :
    ∃ c : ℝ, ∀ P : Matrix k k ℝ, IsUnit P.det → A (P * Pᵀ) = c • (P * Pᵀ)⁻¹ := by
  have orth : ∀ U : Matrix k k ℝ, U * Uᵀ = 1 → A 1 * U = U * A 1 := fun U hU => by
    have hU' : Uᵀ * U = 1 := mul_eq_one_comm.1 hU
    have hd : IsUnit U.det := (Matrix.isUnit_iff_isUnit_det U).1 (IsUnit.of_mul_eq_one _ hU)
    have h := same U 1 hd
    rw [Matrix.mul_one, hU, inv_eq_right_inv hU, transpose_transpose] at h
    calc A 1 * U = U * A 1 * Uᵀ * U := by rw [← h]
      _ = _ := by rw [Matrix.mul_assoc, hU', Matrix.mul_one]
  have off : ∀ i j, i ≠ j → A 1 i j = 0 := fun i j hij => by
    have h := congrFun (congrFun (orth (diagonal fun l => if l = i then -1 else 1) (by
      rw [diagonal_transpose, diagonal_mul_diagonal, ← diagonal_one]; congr 1; ext l; split_ifs <;> simp)) i) j
    rw [mul_diagonal, diagonal_mul, if_neg hij.symm, if_pos rfl] at h; linarith
  have eq : ∀ i j, A 1 i i = A 1 j j := fun i j => by
    by_cases hij : i = j
    · rw [hij]
    let U : Matrix k k ℝ := of fun a b => if Equiv.swap i j a = b then 1 else 0
    have hU : U * Uᵀ = 1 := by
      ext a b
      by_cases h : a = b
      · subst h; simp [U, Matrix.mul_apply]
      · simp [U, Matrix.mul_apply, h, Ne.symm h]
    have h := congrFun (congrFun (orth U hU) i) j
    simp only [U, Matrix.mul_apply, of_apply, ite_mul, one_mul, zero_mul, mul_ite, mul_one, mul_zero, sum_ite_eq, mem_univ, if_true, Equiv.swap_apply_left] at h
    rw [sum_eq_single i (fun l _ hl => if_neg fun e => hl ((Equiv.swap i j).injective (by rw [e, Equiv.swap_apply_left]))) (by simp)] at h
    simpa using h
  rcases isEmpty_or_nonempty k with _ | ⟨⟨o⟩⟩
  · exact ⟨0, fun P _ => Subsingleton.elim _ _⟩
  · refine ⟨A 1 o o, fun P hP => ?_⟩
    have one : A 1 = A 1 o o • (1 : Matrix k k ℝ) := by
      ext i j
      by_cases h : i = j
      · subst h; simp [eq i o]
      · simp [h, off i j h]
    have h := same P 1 hP
    rw [Matrix.mul_one, one] at h
    rw [h, Matrix.mul_inv_rev, transpose_nonsing_inv]; simp

/-- **What the inverse does beside that.** `s` is a net change lived, or a mix of them; `C⁻¹ s` is a want drawn. Of all wants that differ from it by a direction `b` along which `s` came back, it is the one that wavers least from act to act. -/
theorem quietest {C : Matrix k k ℝ} (hC : C.PosDef) (s b : k → ℝ) (back : b ⬝ᵥ s = 0) : (C⁻¹ *ᵥ s) ⬝ᵥ C *ᵥ (C⁻¹ *ᵥ s) + b ⬝ᵥ C *ᵥ b = (C⁻¹ *ᵥ s + b) ⬝ᵥ C *ᵥ (C⁻¹ *ᵥ s + b) := by
  have t : Cᵀ = C := hC.isHermitian
  have u : IsUnit C.det := (Matrix.isUnit_iff_isUnit_det C).1 hC.isUnit
  have a : C *ᵥ (C⁻¹ *ᵥ s) = s := by rw [mulVec_mulVec, mul_nonsing_inv _ u, one_mulVec]
  have c : (C⁻¹ *ᵥ s) ⬝ᵥ C *ᵥ b = 0 := by
    rw [dotProduct_mulVec, ← mulVec_transpose, t, a, dotProduct_comm, back]
  rw [mulVec_add, a, dotProduct_add, add_dotProduct, add_dotProduct, c, back]; ring

/-- **What was not gone yet isn't seen.** Every act of the life moves along `b` by `σ`, forth and back. The reading is nothing and `C` is as sure of `b` as of any other. The body may let `b` go on for ever from the next act on, at any speed and pay: that is in no number here. -/
theorem not_gone_not_seen (b : k → ℝ) {σ : ℝ} (hT : ∀ j ∈ e, Even (T j)) (pos : 0 < ∑ j ∈ e, (T j : ℝ)) (h : ∀ j ∈ e, ∀ t, b ⬝ᵥ x j t = (-1) ^ t * σ) :
    b ⬝ᵥ long e T x *ᵥ b = 0 ∧ b ⬝ᵥ short e T x *ᵥ b = σ ^ 2 := by
  constructor
  · rw [long_form, sum_eq_zero fun j hj => ?_, zero_div]
    rw [sum_congr rfl fun t _ => h j hj t, ← sum_mul]
    obtain ⟨r, hr⟩ := hT j hj
    have : ∀ r : ℕ, ∑ t ∈ range (r + r), (-1 : ℝ) ^ t = 0 := fun r => by
      induction r with
      | zero => simp
      | succ r ih => rw [show r + 1 + (r + 1) = r + r + 1 + 1 by ring, sum_range_succ, sum_range_succ, ih]; ring
    rw [hr, this, zero_mul]; simp
  · rw [short_form, sum_congr rfl fun j hj => sum_congr rfl fun t _ => by rw [h j hj t, mul_pow, ← pow_mul, mul_comm t 2, pow_mul, neg_one_sq, one_pow, one_mul]]
    simp only [sum_const, card_range, nsmul_eq_mul, ← sum_mul]; field_simp

/-- **Once gone, it is seen for long**: one episode with net change `S` along `b` keeps the reading at `S²` over all acts lived. -/
theorem once_gone (b : k → ℝ) {j : J} (hj : j ∈ e) : (∑ t ∈ range (T j), b ⬝ᵥ x j t) ^ 2 / ∑ j ∈ e, (T j : ℝ) ≤ b ⬝ᵥ long e T x *ᵥ b := by
  rw [long_form]; gcongr
  exact single_le_sum (f := fun j => (∑ t ∈ range (T j), b ⬝ᵥ x j t) ^ 2) (fun _ _ => sq_nonneg _) hj
end Draw
end Endless
end Bamdp

#print axioms Bamdp.Endless.collapse
#print axioms Bamdp.Endless.best_for_the_other
#print axioms Bamdp.Endless.collapse_tight
#print axioms Bamdp.Endless.idle_iff
#print axioms Bamdp.Endless.how_many
#print axioms Bamdp.Endless.slow_is_idle
#print axioms Bamdp.Endless.range_or_speed
#print axioms Bamdp.Endless.idle_is_bounded
#print axioms Bamdp.Endless.draw_along
#print axioms Bamdp.Endless.draw_along_inv
#print axioms Bamdp.Endless.comes_back_small
#print axioms Bamdp.Endless.drift_large
#print axioms Bamdp.Endless.at_most_length
#print axioms Bamdp.Endless.steady_is_full
#print axioms Bamdp.Endless.every_basis
#print axioms Bamdp.Endless.only_the_inverse
#print axioms Bamdp.Endless.quietest
#print axioms Bamdp.Endless.not_gone_not_seen
#print axioms Bamdp.Endless.once_gone
