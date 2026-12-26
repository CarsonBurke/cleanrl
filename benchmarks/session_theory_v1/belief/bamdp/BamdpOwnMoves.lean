import BamdpOwnForecast
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Convex.Integral

/-!
# Bodies whose moves aren't known meet `Tells`

`BamdpOwnForecast` bounds what is lost at one state of a memory by the errors of its own forecast along the path that is LIVED, for any forecast that meets `Tells`. Here it is shown that bodies with acts one after the other, moves of any shape and Gaussian chance do meet it, so that theorem is about something.

**The body.** A place `x` in `d` dimensions, known at the start. The way `u` picks each act from all the places met so far in the episode (`act`, so feedback ways too). Then the body goes to `f w (x, act)` and chance `N(0, v I)`. `f` is any measurable function; the world `w` isn't known. The forecast has a drift `g` of its own and the same chance.

* `within_comp`, `one_step`: for any chance, nats add up along two parts, and a pay in `[0, M]` differs by at most `M / 2` for each width of error.
* `balls`, `balls_pay`: for `N(m, v I)` beside `N(m', v I)` the nats are within `|m - m'|² / (2 v)`.
* `path_nats`, `path_first`: the same for `n` acts, with kernels of any kind that may hang on the whole past. Nats: half the squares of the errors along the lived path. Pay: `M / 2` for each error along the told path.
* `body_tells`: `Tells` for the body, any `f`, any `g` with bounded error, any pay in `[0, M]` of the whole path.
* `body_state`, `body_bounded`: if `f w` is within `ζ` widths of `T w φ(x, act)`, with `φ` known, bounded, of any other shape, and the forecast is told by any table `G`, then for any law of the worlds some way `u` has

  `mean loss of u ≤ lam · mean of (∑ |f w - G φ|² / v along the path u lives) + owes K H M b ζ lam`.

  `body_bounded` puts `b` in numbers from the bounds on `T`, `G` and `φ`.
* `body_pay`: the pay unknown too, shown act by act by a coordinate of the place, each cut to `[0, c]`; then `M = H c`.

## Limits

* All limits of `one_state` stay: one state of the memory, one episode, a mean by the law `ν` of the worlds, and `u` is only said to be there. Nothing here says that the squared error summed over a life is small, nor how `G` is learned or `u` found.
* Chance is Gaussian, of one known width `v > 0` in every coordinate. With no chance in some coordinate (a place that is the sum of its speeds, say) this isn't shown: an error there would be endless in widths.
* The keys `φ` are known and bounded, and the worlds a table apart but for `ζ`. So in `body_state` the mean next place is bounded over all places: `next = place + speed` isn't covered unless the known part is taken off first. That is where "of any shape" ends for `body_state`; `body_tells` and `path_nats` don't ask for it.
* `G` is one table for the whole episode: a forecast that learns within the episode isn't covered. An error within `b` widths is asked for at all places, not only at those that are met; bounded tables and keys give one (`far`).
* `|T φ - G φ|` can be many widths where the chance is small; `b` and so `owes` are large then.
* The start is known. A start by chance is met by taking the state after it is seen.

**Not new in kind**, from memory and not looked up: the chain rule of relative entropy, its value for two Gaussians, the simulation lemma, and nonlinear control linear in known keys (Kakade et al. 2020). Read by no one else yet.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnMoves
open OwnForecast

/-! ## One step, any chance -/

section Step
variable {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y]

/-- Nats aren't made by reading. -/
lemma within_map {P Q : Measure X} {D : ℝ} (h : Within P Q D) {g : X → Y} (mg : Measurable g) : Within (P.map g) (Q.map g) D := fun V mV ⟨C, hC⟩ => by
  rw [integral_map mg.aemeasurable mV.aestronglyMeasurable, integral_map (f := fun y => Real.exp (V y)) mg.aemeasurable (Real.measurable_exp.comp mV).aestronglyMeasurable]
  exact h _ (mV.comp mg) ⟨C, fun o => hC _⟩

/-- **Nats add up**: those of the first part, and the mean of those of the next one, along the first part as it is by `P`. -/
theorem within_comp {P Q : Measure X} [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {κ η : Kernel X Y} [IsMarkovKernel κ] [IsMarkovKernel η] {D₀ c : ℝ} {D : X → ℝ}
    (mD : Measurable D) (bD : ∀ x, |D x| ≤ c) (h : Within P Q D₀) (hs : ∀ x, Within (κ x) (η x) (D x)) : Within (P ⊗ₘ κ) (Q ⊗ₘ η) (D₀ + ∫ x, D x ∂P) := fun V mV ⟨C, hC⟩ => by
  have mE : Measurable fun q : X × Y => Real.exp (V q) := Real.measurable_exp.comp mV
  have eb : ∀ q, Real.exp (-C) ≤ Real.exp (V q) ∧ Real.exp (V q) ≤ Real.exp C := fun q => ⟨Real.exp_le_exp.2 (abs_le.1 (hC q)).1, Real.exp_le_exp.2 (abs_le.1 (hC q)).2⟩
  have iE : ∀ x, Integrable (fun y => Real.exp (V (x, y))) (η x) := fun x => exp_tame (V := fun y => V (x, y)) (mV.comp (by fun_prop)) fun y => hC (x, y)
  let I : X → ℝ := fun x => ∫ y, Real.exp (V (x, y)) ∂η x
  have mI : Measurable I := mE.stronglyMeasurable.integral_kernel_prod_right'.measurable
  have I0 : ∀ x, Real.exp (-C) ≤ I x := fun x => by simpa using integral_mono (integrable_const (Real.exp (-C))) (iE x) fun y => (eb (x, y)).1
  have I1 : ∀ x, I x ≤ Real.exp C := fun x => by simpa using integral_mono (iE x) (integrable_const (Real.exp C)) fun y => (eb (x, y)).2
  have Ip : ∀ x, 0 < I x := fun x => (Real.exp_pos _).trans_le (I0 x)
  have bG : ∀ x, |Real.log (I x)| ≤ C := fun x => abs_le.2 ⟨(Real.le_log_iff_exp_le (Ip x)).2 (I0 x), (Real.log_le_iff_le_exp (Ip x)).2 (I1 x)⟩
  have mG : Measurable fun x => Real.log (I x) := Real.measurable_log.comp mI
  have mS : Measurable fun x => ∫ y, V (x, y) ∂κ x := mV.stronglyMeasurable.integral_kernel_prod_right'.measurable
  have iS : Integrable (fun x => ∫ y, V (x, y) ∂κ x) P := tame mS fun x => mean_le _ (fun y => V (x, y)) _ fun y => hC _
  rw [Measure.integral_compProd (tame mV hC), Measure.integral_compProd (tame mE fun q => by rw [abs_of_pos (Real.exp_pos _)]; exact (eb q).2)]
  have h1 : ∫ x, ∫ y, V (x, y) ∂κ x ∂P - ∫ x, D x ∂P ≤ ∫ x, Real.log (I x) ∂P := by
    rw [← integral_sub iS (tame mD bD)]
    exact integral_mono (iS.sub (tame mD bD)) (tame mG bG) fun x => (Real.le_log_iff_exp_le (Ip x)).2 (hs x _ (mV.comp (by fun_prop)) ⟨C, fun y => hC _⟩)
  refine (Real.exp_le_exp.2 (by linarith)).trans ((h _ mG ⟨C, bG⟩).trans (le_of_eq ?_))
  exact integral_congr_ae (.of_forall fun x => Real.exp_log (Ip x))

/-- **What a pay in `[0, M]` can differ by**: `M / 2` for each width the two laws are apart. -/
theorem one_step {P Q : Measure X} [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {a M : ℝ} (h : Within P Q (a ^ 2 / 2)) (a0 : 0 ≤ a)
    {R : X → ℝ} (mR : Measurable R) (R0 : ∀ o, 0 ≤ R o) (R1 : ∀ o, R o ≤ M) (M0 : 0 ≤ M) : |∫ o, R o ∂P - ∫ o, R o ∂Q| ≤ M / 2 * a := by
  rw [abs_sub_comm]
  rcases M0.eq_or_lt with rfl | M0
  · have : ∀ o, R o = 0 := fun o => le_antisymm (R1 o) (R0 o)
    simp [this]
  rcases a0.eq_or_lt with rfl | a0
  · refine le_of_forall_pos_le_add fun ε hε => (pays h mR R0 R1 (t := 8 * ε / M ^ 2) (by positivity)).trans (le_of_eq ?_)
    field_simp; ring
  · refine (pays h mR R0 R1 (t := 2 * a / M) (by positivity)).trans (le_of_eq ?_)
    field_simp; ring

end Step

/-! ## One step of Gaussian chance -/

section Gauss

/-- Two bells of one width on the line. -/
lemma bell (m m' : ℝ) {v : ℝ≥0} (hv : v ≠ 0) : Within (gaussianReal m v) (gaussianReal m' v) ((m - m') ^ 2 / (2 * v)) := fun V mV ⟨C, hC⟩ => by
  have v0 : (0 : ℝ) < v := by positivity
  let L : ℝ → ℝ := fun x => (m' - m) / v * x - (m' ^ 2 - m ^ 2) / (2 * v)
  have ix : Integrable (fun x : ℝ => x) (gaussianReal m v) := (memLp_id_gaussianReal (μ := m) (v := v) 1).integrable (by simp)
  have iL : Integrable L (gaussianReal m v) := (ix.const_mul _).sub (integrable_const _)
  have iV : Integrable V (gaussianReal m v) := tame mV hC
  have eL : ∫ x, L x ∂gaussianReal m v = -((m - m') ^ 2 / (2 * v)) := by
    change ∫ x, ((m' - m) / v * x - (m' ^ 2 - m ^ 2) / (2 * v)) ∂_ = _
    rw [integral_sub (ix.const_mul _) (integrable_const _), integral_const_mul, integral_id_gaussianReal]
    simp; field_simp; ring
  have mL : Measurable L := by fun_prop
  have iE : Integrable (fun x => Real.exp (V x + L x)) (gaussianReal m v) := by
    have i1 : Integrable (fun x => Real.exp C * (Real.exp ((m' - m) / v * x) * Real.exp (-((m' ^ 2 - m ^ 2) / (2 * v))))) (gaussianReal m v) := ((integrable_exp_mul_gaussianReal _).mul_const _).const_mul _
    refine i1.mono' (Real.measurable_exp.comp (mV.add mL)).aestronglyMeasurable (.of_forall fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), ← Real.exp_add, ← Real.exp_add]
    exact Real.exp_le_exp.2 (by have := (abs_le.1 (hC x)).2; change V x + (_ - _) ≤ _; linarith)
  have j := convexOn_exp.map_integral_le Real.continuous_exp.continuousOn isClosed_univ (.of_forall fun x => Set.mem_univ (V x + L x)) (iV.add iL) iE
  rw [integral_add iV iL, eL, ← sub_eq_add_neg] at j
  refine j.trans (le_of_eq ?_)
  rw [integral_gaussianReal_eq_integral_smul hv, integral_gaussianReal_eq_integral_smul hv]
  refine integral_congr_ae (.of_forall fun x => ?_)
  simp only [smul_eq_mul, gaussianPDFReal_def, mul_assoc]
  rw [← Real.exp_add, ← Real.exp_add]
  congr 2
  change _ + (V x + ((m' - m) / v * x - (m' ^ 2 - m ^ 2) / (2 * v))) = _
  field_simp; ring

lemma within_equiv {α β : Type*} [Fintype α] [Fintype β] (e : α ≃ β) (P Q : β → Measure ℝ) [∀ i, IsProbabilityMeasure (P i)] [∀ i, IsProbabilityMeasure (Q i)] (D : β → ℝ)
    (h : Within (Measure.pi fun i => P (e i)) (Measure.pi fun i => Q (e i)) (∑ i, D (e i))) : Within (Measure.pi P) (Measure.pi Q) (∑ i, D i) := by
  have := within_map h (MeasurableEquiv.piCongrLeft (fun _ => ℝ) e).measurable
  rw [Measure.pi_map_piCongrLeft e P, Measure.pi_map_piCongrLeft e Q] at this
  rw [← e.sum_comp D]; exact this

lemma within_option {α : Type*} [Fintype α] (P Q : Option α → Measure ℝ) [∀ i, IsProbabilityMeasure (P i)] [∀ i, IsProbabilityMeasure (Q i)] (D : Option α → ℝ)
    (h : Within (Measure.pi fun i => P (some i)) (Measure.pi fun i => Q (some i)) (∑ i, D (some i))) (h0 : Within (P none) (Q none) (D none)) : Within (Measure.pi P) (Measure.pi Q) (∑ i, D i) := by
  have h1 := within_comp (κ := Kernel.const _ (P none)) (η := Kernel.const _ (Q none)) (D := fun _ => D none) measurable_const (fun _ => le_rfl) h fun _ => h0
  rw [Measure.compProd_const, Measure.compProd_const] at h1
  have h2 := within_map h1 (MeasurableEquiv.piOptionEquivProd fun _ : Option α => ℝ).symm.measurable
  rw [Measure.pi_map_piOptionEquivProd, Measure.pi_map_piOptionEquivProd] at h2
  have e : ∑ i, D i = ∑ i, D (some i) + ∫ _, D none ∂Measure.pi fun i => P (some i) := by rw [Fintype.sum_option, add_comm]; simp
  rw [e]; exact h2

/-- The claim of `within_pi` for one set of parts. -/
def Adds (d : Type*) [Fintype d] : Prop := ∀ (P Q : d → Measure ℝ) (_ : ∀ i, IsProbabilityMeasure (P i)) (_ : ∀ i, IsProbabilityMeasure (Q i)) (D : d → ℝ),
  (∀ i, Within (P i) (Q i) (D i)) → Within (Measure.pi P) (Measure.pi Q) (∑ i, D i)

/-- Nats of parts that hang on nothing in common add up. -/
lemma within_pi (d : Type*) [Fintype d] : Adds d := by
  refine Fintype.induction_empty_option (P := fun d _ => Adds d) ?_ ?_ ?_ d
  · intro α β _ e ih P Q _ _ D h
    let _ := Fintype.ofEquiv β e.symm
    exact within_equiv e P Q D (ih _ _ (fun _ => inferInstance) (fun _ => inferInstance) _ fun i => h (e i))
  · intro P Q _ _ D _ V mV _
    rw [Measure.pi_of_empty, Measure.pi_of_empty]; simp
  · intro α _ ih P Q _ _ D h
    exact within_option P Q D (ih _ _ (fun _ => inferInstance) (fun _ => inferInstance) _ fun i => h (some i)) (h none)

variable {d : Type*} [Fintype d]

/-- The law `N(m, v I)`. -/
noncomputable def ball (v : ℝ≥0) (m : d → ℝ) : Measure (d → ℝ) := Measure.pi fun i => gaussianReal (m i) v
instance (v : ℝ≥0) (m : d → ℝ) : IsProbabilityMeasure (ball v m) := by unfold ball; infer_instance

/-- **Two bells in `d` dimensions**: half the square of the way between them, in widths. -/
theorem balls (m m' : d → ℝ) {v : ℝ≥0} (hv : v ≠ 0) : Within (ball v m) (ball v m') (OwnForecast.sq (m - m') / (2 * v)) := by
  have h := within_pi d (fun i => gaussianReal (m i) v) (fun i => gaussianReal (m' i) v) (fun _ => inferInstance) (fun _ => inferInstance) _ fun i => bell (m i) (m' i) hv
  rw [← sum_div] at h
  have : OwnForecast.sq (m - m') = ∑ i, (m i - m' i) ^ 2 := sum_congr rfl fun i _ => (pow_two (m i - m' i)).symm
  rw [this]; exact h

/-- So a pay in `[0, M]` differs by no more than `M / 2` for each width between two bells. -/
theorem balls_pay (m m' : d → ℝ) {v : ℝ≥0} (hv : v ≠ 0) {R : (d → ℝ) → ℝ} (mR : Measurable R) {M : ℝ} (R0 : ∀ o, 0 ≤ R o) (R1 : ∀ o, R o ≤ M) (M0 : 0 ≤ M) :
    |∫ o, R o ∂ball v m - ∫ o, R o ∂ball v m'| ≤ M / 2 * (len (m - m') / √(v : ℝ)) := by
  refine one_step ?_ (div_nonneg (len_nonneg _) (Real.sqrt_nonneg _)) mR R0 R1 M0
  have e : √(v : ℝ) ^ 2 = v := Real.sq_sqrt v.2
  rw [div_pow, len_sq, e, div_div, mul_comm (v : ℝ)]; exact balls m m' hv

/-- `N(g θ, v I)` as a kernel. -/
noncomputable def chance {Θ : Type*} [MeasurableSpace Θ] (v : ℝ≥0) (g : Θ → d → ℝ) (hg : Measurable g) : Kernel Θ (d → ℝ) :=
  (Kernel.deterministic g hg ×ₖ Kernel.const Θ (ball v 0)).map fun p => p.1 + p.2

instance {Θ : Type*} [MeasurableSpace Θ] (v : ℝ≥0) (g : Θ → d → ℝ) (hg : Measurable g) : IsMarkovKernel (chance v g hg) := Kernel.IsMarkovKernel.map _ (by fun_prop)

lemma chance_apply {Θ : Type*} [MeasurableSpace Θ] (v : ℝ≥0) (g : Θ → d → ℝ) (hg : Measurable g) (θ : Θ) : chance v g hg θ = ball v (g θ) := by
  rw [chance, Kernel.map_apply _ (by fun_prop), Kernel.prod_apply, Kernel.deterministic_apply, Kernel.const_apply, Measure.dirac_prod, Measure.map_map (by fun_prop) (by fun_prop)]
  have := Measure.pi_map_pi (μ := fun _ : d => gaussianReal 0 v) (f := fun i x => g θ i + x) fun i => by fun_prop
  simp only [gaussianReal_map_const_add, zero_add] at this
  exact this

end Gauss

/-! ## Acts that follow each other -/

section Chain
variable {X Θ Θ' : Type*} [MeasurableSpace X] [MeasurableSpace Θ] [MeasurableSpace Θ']

/-- What has been met before act `i`. -/
def past {n : ℕ} (i : Fin n) (o : Fin n → X) : Fin i → X := fun j => o ⟨j, j.2.trans i.2⟩
lemma past_meas {n : ℕ} (i : Fin n) : Measurable (past (X := X) i) := by unfold past; fun_prop

/-- One more place at the end. -/
def more (n : ℕ) (p : (Fin n → X) × X) : Fin (n + 1) → X := Fin.snoc (α := fun _ => X) p.1 p.2
lemma more_meas (n : ℕ) : Measurable (more (X := X) n) := by
  refine measurable_pi_iff.2 fun i => ?_
  induction i using Fin.lastCases with
  | last => simpa [more] using measurable_snd
  | cast i => simpa [more] using (by fun_prop : Measurable fun p : (Fin n → X) × X => p.1 i)
lemma past_more {n : ℕ} (i : Fin n) (p : (Fin n → X) × X) : past i.castSucc (more n p) = past i p.1 := by
  ext j; exact Fin.snoc_castSucc (α := fun _ => X) p.2 p.1 ⟨j, j.2.trans i.2⟩
lemma past_last {n : ℕ} (p : (Fin n → X) × X) : past (Fin.last n) (more n p) = p.1 := by
  ext j; exact Fin.snoc_castSucc (α := fun _ => X) p.2 p.1 j

/-- **The law of `n` places met one after the other**, each by a kernel that is told all the places before it. -/
noncomputable def path (K : ∀ m, Kernel (Θ × (Fin m → X)) X) : ∀ n, Kernel Θ (Fin n → X)
  | 0 => Kernel.const Θ (Measure.dirac Fin.elim0)
  | n + 1 => (path K n ⊗ₖ K n).map (more n)

variable (K : ∀ m, Kernel (Θ × (Fin m → X)) X) [∀ m, IsMarkovKernel (K m)] (K' : ∀ m, Kernel (Θ' × (Fin m → X)) X) [∀ m, IsMarkovKernel (K' m)]

instance path_markov : ∀ n, IsMarkovKernel (path K n)
  | 0 => by unfold path; infer_instance
  | n + 1 => by have := path_markov n; unfold path; exact Kernel.IsMarkovKernel.map _ (more_meas n)

lemma path_succ (n : ℕ) (θ : Θ) : path K (n + 1) θ = (path K n θ ⊗ₘ (K n).sectR θ).map (more n) := by
  rw [path, Kernel.map_apply _ (more_meas n), Kernel.compProd_apply_eq_compProd_sectR]

/-- A mean along `n + 1` places, the last one taken first. -/
lemma path_mean (n : ℕ) (θ : Θ) {f : (Fin (n + 1) → X) → ℝ} (mf : Measurable f) {C : ℝ} (hf : ∀ o, |f o| ≤ C) :
    ∫ o, f o ∂path K (n + 1) θ = ∫ x, ∫ y, f (more n (x, y)) ∂K n (θ, x) ∂path K n θ := by
  rw [path_succ, integral_map (more_meas n).aemeasurable mf.aestronglyMeasurable, Measure.integral_compProd (f := fun p => f (more n p)) (tame (mf.comp (more_meas n)) fun _ => hf _)]
  rfl

/-- A sum over the acts, along `n + 1` places. -/
lemma path_sum (n : ℕ) (θ : Θ) {a : ∀ m, (Fin m → X) → ℝ} (ma : ∀ m, Measurable (a m)) {c : ℝ} (ha : ∀ m x, |a m x| ≤ c) :
    ∫ o, ∑ i : Fin (n + 1), a i (past i o) ∂path K (n + 1) θ = ∫ o, ∑ i : Fin n, a i (past i o) ∂path K n θ + ∫ x, a n x ∂path K n θ := by
  have ms : ∀ n, Measurable fun o : Fin n → X => ∑ i : Fin n, a i (past i o) := fun n => Finset.measurable_sum _ fun i _ => (ma i).comp (past_meas i)
  have bs : ∀ n (o : Fin n → X), |∑ i : Fin n, a i (past i o)| ≤ n * c := fun n o => by
    have h : ∀ i ∈ (univ : Finset (Fin n)), |a i (past i o)| ≤ c := fun i _ => ha _ _
    exact (abs_sum_le_sum_abs _ _).trans ((sum_le_sum h).trans (by simp))
  rw [path_mean K n θ (ms _) (bs (n + 1)), ← integral_add (tame (ms n) (bs n)) (tame (ma n) (ha n))]
  refine integral_congr_ae (.of_forall fun x => ?_)
  have : ∀ y, ∑ i : Fin (n + 1), a i (past i (more n (x, y))) = ∑ i : Fin n, a i (past i x) + a n x := fun y => by
    rw [Fin.sum_univ_castSucc, past_last]
    congr 1
    exact sum_congr rfl fun i _ => by rw [past_more]; rfl
  simp [this]

variable {K K'} {θ : Θ} {θ' : Θ'} {a : ∀ m, (Fin m → X) → ℝ} (ma : ∀ m, Measurable (a m)) {c : ℝ} (a0 : ∀ m x, 0 ≤ a m x) (ha : ∀ m x, a m x ≤ c)
  (h : ∀ m x, Within (K m (θ, x)) (K' m (θ', x)) (a m x ^ 2 / 2))
include ma a0 ha h

/-- **The nats of a whole path**: half the squares of the errors act by act, along the path of `K`. -/
theorem path_nats (n : ℕ) : Within (path K n θ) (path K' n θ') ((∫ o, ∑ i : Fin n, a i (past i o) ^ 2 ∂path K n θ) / 2) := by
  induction n with
  | zero => intro V mV _; simp [path]
  | succ n ih =>
    have b2 : ∀ m x, |a m x ^ 2| ≤ c ^ 2 := fun m x => by rw [abs_of_nonneg (sq_nonneg _)]; exact pow_le_pow_left₀ (a0 m x) (ha m x) 2
    rw [path_sum K n θ (a := fun m x => a m x ^ 2) (fun m => (ma m).pow_const 2) b2, add_div, path_succ K, path_succ K']
    have b3 : ∀ x, |a n x ^ 2 / 2| ≤ c ^ 2 / 2 := fun x => by rw [abs_div, abs_two]; exact div_le_div_of_nonneg_right (b2 n x) zero_le_two
    have h1 := within_comp (κ := (K n).sectR θ) (η := (K' n).sectR θ') (D := fun x => a n x ^ 2 / 2) (((ma n).pow_const 2).div_const 2) b3 ih (h n)
    rw [integral_div] at h1
    exact within_map h1 (more_meas n)

/-- **What a whole path earns by the one law and the other**: `M / 2` for each error on the path of `K'`, whatever is paid of the whole path. -/
theorem path_first {M : ℝ} (M0 : 0 ≤ M) (n : ℕ) : ∀ {R : (Fin n → X) → ℝ}, Measurable R → (∀ o, 0 ≤ R o) → (∀ o, R o ≤ M) →
    |∫ o, R o ∂path K n θ - ∫ o, R o ∂path K' n θ'| ≤ M / 2 * ∫ o, ∑ i : Fin n, a i (past i o) ∂path K' n θ' := by
  induction n with
  | zero => intro R _ _ _; simp [path]
  | succ n ih =>
    intro R mR R0 R1
    have bR : ∀ o, |R o| ≤ M := fun o => by rw [abs_of_nonneg (R0 o)]; exact R1 o
    have ba : ∀ m x, |a m x| ≤ c := fun m x => by rw [abs_of_nonneg (a0 m x)]; exact ha m x
    have mm : Measurable fun q : (Fin n → X) × X => R (more n q) := mR.comp (more_meas n)
    let r : (Fin n → X) → ℝ := fun x => ∫ y, R (more n (x, y)) ∂K n (θ, x)
    let r' : (Fin n → X) → ℝ := fun x => ∫ y, R (more n (x, y)) ∂K' n (θ', x)
    have mr : Measurable r := (mm.stronglyMeasurable.integral_kernel_prod_right' (κ := (K n).sectR θ)).measurable
    have mr' : Measurable r' := (mm.stronglyMeasurable.integral_kernel_prod_right' (κ := (K' n).sectR θ')).measurable
    have br : ∀ x, |r x| ≤ M := fun x => mean_le _ (fun y => R (more n (x, y))) _ fun y => bR _
    have br' : ∀ x, |r' x| ≤ M := fun x => mean_le _ (fun y => R (more n (x, y))) _ fun y => bR _
    have h1 := ih mr (fun x => integral_nonneg fun y => R0 _) fun x => (le_abs_self _).trans (br x)
    have h2 : |∫ x, r x ∂path K' n θ' - ∫ x, r' x ∂path K' n θ'| ≤ M / 2 * ∫ x, a n x ∂path K' n θ' := by
      rw [← integral_sub (tame mr br) (tame mr' br'), ← integral_const_mul]
      refine (abs_integral_le_integral_abs).trans (integral_mono ((tame mr br).sub (tame mr' br')).abs ((tame (ma n) (ba n)).const_mul _) fun x => ?_)
      exact one_step (h n x) (a0 n x) (mm.comp (by fun_prop : Measurable fun y : X => (x, y))) (fun y => R0 _) (fun y => R1 _) M0
    rw [path_mean K n θ mR bR, path_mean K' n θ' mR bR, path_sum K' n θ' ma ba, mul_add]
    exact (abs_sub_le _ (∫ x, r x ∂path K' n θ') _).trans (add_le_add h1 h2)

end Chain

/-! ## The body -/

section Body
variable {W U Z d k : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace Z] [Fintype d] [Fintype k]

/-- Where the body is before act `m`: at `x₀` before the first one, and else where the last one brought it. -/
def place (x₀ : d → ℝ) : ∀ m, (Fin m → d → ℝ) → d → ℝ
  | 0, _ => x₀
  | m + 1, o => o (Fin.last m)
lemma place_meas (x₀ : d → ℝ) : ∀ m, Measurable (place x₀ m)
  | 0 => measurable_const
  | m + 1 => measurable_pi_apply (Fin.last m)

/-- The place and the act the way `u` does there, from all that was met in the episode. -/
def spot (x₀ : d → ℝ) (act : ∀ m, U × (Fin m → d → ℝ) → Z) (m : ℕ) (p : U × (Fin m → d → ℝ)) : (d → ℝ) × Z := (place x₀ m p.2, act m p)
lemma spot_meas (x₀ : d → ℝ) {act : ∀ m, U × (Fin m → d → ℝ) → Z} (mact : ∀ m, Measurable (act m)) (m : ℕ) : Measurable (spot x₀ act m) :=
  ((place_meas x₀ m).comp measurable_snd).prodMk (mact m)

variable (x₀ : d → ℝ) {act : ∀ m, U × (Fin m → d → ℝ) → Z} (mact : ∀ m, Measurable (act m)) {f : W → (d → ℝ) × Z → d → ℝ} (mf : Measurable fun q : W × ((d → ℝ) × Z) => f q.1 q.2)
  {g : (d → ℝ) × Z → d → ℝ} (mg : Measurable g) (v : ℝ≥0) (H : ℕ)

include mact mf in
lemma lived_meas (m : ℕ) : Measurable fun q : (W × U) × (Fin m → d → ℝ) => f q.1.1 (spot x₀ act m (q.1.2, q.2)) :=
  mf.comp (f := fun q : (W × U) × (Fin m → d → ℝ) => (q.1.1, spot x₀ act m (q.1.2, q.2))) (by have := spot_meas x₀ mact m; fun_prop)

/-- **The path that is lived**: in the world `w`, by the way `u`, each next place is `f w (place, act)` and Gaussian chance of variance `v`. -/
noncomputable def lived : Kernel (W × U) (Fin H → d → ℝ) :=
  path (fun m => chance v (fun q : (W × U) × (Fin m → d → ℝ) => f q.1.1 (spot x₀ act m (q.1.2, q.2))) (lived_meas x₀ mact mf m)) H

/-- **The path that is told**: the same, with one drift `g` for all worlds. -/
noncomputable def told : Kernel U (Fin H → d → ℝ) := path (fun m => chance v (fun q : U × (Fin m → d → ℝ) => g (spot x₀ act m q)) (mg.comp (spot_meas x₀ mact m))) H

instance : IsMarkovKernel (lived x₀ mact mf v H) := by unfold lived; infer_instance
instance : IsMarkovKernel (told x₀ mact mg v H) := by unfold told; infer_instance

/-- How far the told drift is off at act `i`, in widths of the chance. -/
noncomputable def miss (act : ∀ m, U × (Fin m → d → ℝ) → Z) (f : W → (d → ℝ) × Z → d → ℝ) (g : (d → ℝ) × Z → d → ℝ) (w : W) (i : Fin H) (p : U × (Fin H → d → ℝ)) : d → ℝ :=
  (√(v : ℝ))⁻¹ • (f w (spot x₀ act i (p.1, past i p.2)) - g (spot x₀ act i (p.1, past i p.2)))

lemma sq_smul (c : ℝ) (x : d → ℝ) : OwnForecast.sq (c • x) = c ^ 2 * OwnForecast.sq x := by
  simp only [OwnForecast.sq, smul_dotProduct, dotProduct_smul, smul_eq_mul]; ring
lemma len_smul {c : ℝ} (hc : 0 ≤ c) (x : d → ℝ) : len (c • x) = c * len x := by
  unfold len; rw [WithLp.toLp_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hc]

variable {v H} {b M : ℝ}

/-- **Real bodies with unknown moves of any shape meet `Tells`**: any drift `f`, any told drift `g`, any pay of the whole path. -/
theorem body_tells (hv : v ≠ 0) (hb : ∀ w z, len (f w z - g z) ≤ b * √(v : ℝ)) {R : U × (Fin H → d → ℝ) → ℝ} (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M) (M0 : 0 ≤ M) :
    Tells (lived x₀ mact mf v H) (told x₀ mact mg v H) R M (miss x₀ v H act f g) := by
  have v0 : (0 : ℝ) < v := by positivity
  have r0 : 0 < √(v : ℝ) := Real.sqrt_pos.2 v0
  let a : W → U → ∀ m, (Fin m → d → ℝ) → ℝ := fun w u m x => len ((√(v : ℝ))⁻¹ • (f w (spot x₀ act m (u, x)) - g (spot x₀ act m (u, x))))
  have ma : ∀ w u m, Measurable (a w u m) := fun w u m => by
    have h1 := spot_meas x₀ mact m
    have h2 : Measurable fun x : Fin m → d → ℝ => f w (spot x₀ act m (u, x)) := mf.comp (f := fun x => (w, spot x₀ act m (u, x))) (by fun_prop)
    have h3 : Measurable fun x : Fin m → d → ℝ => g (spot x₀ act m (u, x)) := mg.comp (by fun_prop)
    exact len_meas fun i => (((measurable_pi_apply i).comp h2).sub ((measurable_pi_apply i).comp h3)).const_mul _
  have a0 : ∀ w u m x, 0 ≤ a w u m x := fun w u m x => len_nonneg _
  have ha : ∀ w u m x, a w u m x ≤ b := fun w u m x => by
    change len _ ≤ b
    rw [len_smul (inv_nonneg.2 r0.le), inv_mul_le_iff₀ r0, mul_comm]; exact hb _ _
  have hW := fun w u m (x : Fin m → d → ℝ) => show Within (chance v (fun q : (W × U) × (Fin m → d → ℝ) => f q.1.1 (spot x₀ act m (q.1.2, q.2))) (lived_meas x₀ mact mf m) ((w, u), x))
      (chance v (fun q : U × (Fin m → d → ℝ) => g (spot x₀ act m q)) (mg.comp (spot_meas x₀ mact m)) (u, x)) (a w u m x ^ 2 / 2) by
    rw [chance_apply, chance_apply]
    have h := balls (f w (spot x₀ act m (u, x))) (g (spot x₀ act m (u, x))) hv
    have e : a w u m x ^ 2 / 2 = OwnForecast.sq (f w (spot x₀ act m (u, x)) - g (spot x₀ act m (u, x))) / (2 * v) := by
      change len _ ^ 2 / 2 = _
      rw [len_sq, sq_smul, inv_pow, Real.sq_sqrt v0.le]; field_simp
    rw [e]; exact h
  constructor
  · intro w u
    have h := path_nats (ma w u) (a0 w u) (ha w u) (hW w u) H
    have e : off (lived x₀ mact mf v H) (miss x₀ v H act f g) w u = ∫ o, ∑ i : Fin H, a w u i (past i o) ^ 2 ∂lived x₀ mact mf v H (w, u) :=
      integral_congr_ae (.of_forall fun o => sum_congr rfl fun i _ => (len_sq _).symm)
    rw [e]; exact h
  · intro w u
    exact (le_abs_self _).trans (path_first (ma w u) (a0 w u) (ha w u) (hW w u) M0 H (R := fun o => R (u, o)) (mR.comp (by fun_prop)) (fun o => R0 _) fun o => R1 _)

variable {T : W → Matrix d k ℝ} (mT : ∀ i a, Measurable fun w => T w i a) {φ : (d → ℝ) × Z → k → ℝ} (mφ : Measurable φ) (G : Matrix d k ℝ)

/-- What the forecast's own table `G` guess of the next place. -/
def guess (G : Matrix d k ℝ) (φ : (d → ℝ) × Z → k → ℝ) (z : (d → ℝ) × Z) : d → ℝ := G *ᵥ φ z
include mφ in
lemma guess_meas : Measurable (guess G φ) := measurable_pi_iff.2 fun _ => Finset.measurable_sum _ fun a _ => ((measurable_pi_apply a).comp mφ).const_mul _

/-- The squared errors of the told drift along the lived path, not yet in widths. -/
noncomputable def astray (g : (d → ℝ) × Z → d → ℝ) (w : W) (u : U) : ℝ :=
  ∫ o, ∑ i : Fin H, OwnForecast.sq (f w (spot x₀ act i (u, past i o)) - g (spot x₀ act i (u, past i o))) ∂lived x₀ mact mf v H (w, u)

lemma off_astray (w : W) (u : U) : off (lived x₀ mact mf v H) (miss x₀ v H act f g) w u = astray x₀ mact mf (v := v) (H := H) g w u / v := by
  rw [astray, ← integral_div]
  refine integral_congr_ae (.of_forall fun o => ?_)
  have e : √(v : ℝ) ^ 2 = v := Real.sq_sqrt v.2
  simp only [miss, sq_smul, inv_pow, e, sum_div]
  exact sum_congr rfl fun i _ => inv_mul_eq_div _ _

include mT mφ in
/-- **`one_state` for bodies with unknown moves.** World `w` moves the body by `f w`, within `ζ` widths of `T w φ`, with `φ` any bounded measurable keys of place and act. The agent's forecast is told by any table `G`. For any law `ν` of the worlds, some way `u` loses, beside the best way of each world, no more than `lam` times the squared error of `G` along the path `u` lives, in widths, and `owes`. -/
theorem body_state [DecidableEq k] [NeZero H] (ν : Measure W) [IsProbabilityMeasure ν] (hv : v ≠ 0) {D C ζ lam : ℝ} (hT : ∀ w i a, |T w i a| ≤ D) (hφ : ∀ z a, |φ z a| ≤ C)
    (ζ0 : 0 ≤ ζ) (fit : ∀ w z, len (f w z - T w *ᵥ φ z) ≤ ζ * √(v : ℝ)) (b0 : 0 < b) (hb : ∀ w z, len (f w z - G *ᵥ φ z) ≤ b * √(v : ℝ))
    {R : U × (Fin H → d → ℝ) → ℝ} (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M) (M0 : 0 < M) {best : W → U} (mb : Measurable best) (l0 : 0 < lam) :
    ∃ u, ∫ w, (∫ o, R (best w, o) ∂lived x₀ mact mf v H (w, best w) - ∫ o, R (u, o) ∂lived x₀ mact mf v H (w, u)) ∂ν
      ≤ lam * ∫ w, astray x₀ mact mf (v := v) (H := H) (guess G φ) w u / v ∂ν + owes (Fintype.card k) H M b ζ lam := by
  have v0 : (0 : ℝ) < v := by positivity
  have r0 : 0 < √(v : ℝ) := Real.sqrt_pos.2 v0
  have mG := guess_meas mφ G
  have ms : ∀ i : Fin H, Measurable fun p : U × (Fin H → d → ℝ) => spot x₀ act i (p.1, past i p.2) := fun i => (spot_meas x₀ mact i).comp (measurable_fst.prodMk ((past_meas i).comp measurable_snd))
  have key := one_state (ι := Fin H) (A := fun w => (√(v : ℝ))⁻¹ • (T w - G)) (φ := fun i p => φ (spot x₀ act i (p.1, past i p.2))) (D := (√(v : ℝ))⁻¹ * (D + ∑ i, ∑ a, |G i a|)) (C := C) (b := b) (ζ := ζ) (best := best) ν
    (body_tells x₀ mact mf mG hv hb mR R0 R1 M0.le) mR R0 R1 M0
    (fun i r => by
      have h1 := ms i
      have h2 : Measurable fun x : W × (U × (Fin H → d → ℝ)) => f x.1 (spot x₀ act i (x.2.1, past i x.2.2)) := mf.comp (f := fun x : W × (U × (Fin H → d → ℝ)) => (x.1, spot x₀ act i (x.2.1, past i x.2.2))) (measurable_fst.prodMk (h1.comp measurable_snd))
      have h3 : Measurable fun x : W × (U × (Fin H → d → ℝ)) => guess G φ (spot x₀ act i (x.2.1, past i x.2.2)) := mG.comp (h1.comp measurable_snd)
      exact (((measurable_pi_apply r).comp h2).sub ((measurable_pi_apply r).comp h3)).const_mul _)
    (fun w i x => by
      rw [← len_sq]
      refine pow_le_pow_left₀ (len_nonneg _) ?_ 2
      rw [miss, len_smul (inv_nonneg.2 r0.le), inv_mul_le_iff₀ r0, mul_comm]; exact hb _ _)
    b0 (fun i a => ((measurable_pi_apply a).comp mφ).comp (ms i)) (fun i x a => hφ _ a)
    (fun i a => ((mT i a).sub_const _).const_mul _)
    (fun w i a => by
      change |(√(v : ℝ))⁻¹ * (T w i a - G i a)| ≤ _
      rw [abs_mul, abs_of_pos (inv_pos.2 r0)]
      refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans (add_le_add (hT w i a) ?_)) (inv_pos.2 r0).le
      exact (single_le_sum (f := fun a => |G i a|) (fun _ _ => abs_nonneg _) (mem_univ a)).trans (single_le_sum (f := fun i => ∑ a, |G i a|) (fun _ _ => sum_nonneg fun _ _ => abs_nonneg _) (mem_univ i)))
    ζ0 (fun w i x => by
      rw [miss, smul_mulVec, ← smul_sub, len_smul (inv_nonneg.2 r0.le), inv_mul_le_iff₀ r0, mul_comm, sub_mulVec, guess, sub_sub_sub_cancel_right]; exact fit _ _)
    mb l0
  obtain ⟨u, hu⟩ := key
  refine ⟨u, ?_⟩
  simp only [off_astray, Fintype.card_fin] at hu
  exact hu

/-- An error bound `b` there always is: from the bounds of the tables and the keys. -/
lemma far {D C ζ : ℝ} (hv : v ≠ 0) (hT : ∀ w i a, |T w i a| ≤ D) (hG : ∀ i a, |G i a| ≤ D) (hφ : ∀ z a, |φ z a| ≤ C) (fit : ∀ w z, len (f w z - T w *ᵥ φ z) ≤ ζ * √(v : ℝ)) (w : W) (z : (d → ℝ) × Z) :
    len (f w z - G *ᵥ φ z) ≤ (ζ + Fintype.card d * (Fintype.card k * (2 * D * C)) / √(v : ℝ)) * √(v : ℝ) := by
  have r0 : 0 < √(v : ℝ) := Real.sqrt_pos.2 (by positivity)
  rw [add_mul, div_mul_cancel₀ _ r0.ne']
  have h1 : f w z - G *ᵥ φ z = (f w z - T w *ᵥ φ z) + (T w - G) *ᵥ φ z := by rw [sub_mulVec]; abel
  have h2 : ∀ x : d → ℝ, len x ≤ ∑ i, |x i| := fun x => by
    have h0 : 0 ≤ ∑ i, |x i| := sum_nonneg fun _ _ => abs_nonneg _
    refine (abs_le_of_sq_le_sq' ?_ h0).2
    rw [len_sq]
    calc OwnForecast.sq x = ∑ i, |x i| ^ 2 := sum_congr rfl fun i _ => by rw [sq_abs, pow_two]
      _ ≤ _ := sum_sq_le_sq_sum_of_nonneg fun i _ => abs_nonneg _
  have h3 : len ((T w - G) *ᵥ φ z) ≤ Fintype.card d * (Fintype.card k * (2 * D * C)) := by
    refine (h2 _).trans ((sum_le_sum fun i _ => mulVec_bdd (A := fun w => T w - G) (D := 2 * D) (fun w i a => ?_) w (hφ z) i).trans (by simp))
    exact (abs_sub _ _).trans (by linarith [hT w i a, hG i a])
  rw [h1]
  refine le_trans ?_ (add_le_add (fit w z) h3)
  unfold len; rw [WithLp.toLp_add]; exact norm_add_le _ _

include mT mφ in
/-- **`body_state` from bounds on tables and keys alone**: `b` is put in numbers. -/
theorem body_bounded [DecidableEq k] [NeZero H] (ν : Measure W) [IsProbabilityMeasure ν] (hv : v ≠ 0) {D C ζ lam : ℝ} (hT : ∀ w i a, |T w i a| ≤ D) (hG : ∀ i a, |G i a| ≤ D) (hφ : ∀ z a, |φ z a| ≤ C)
    (ζ0 : 0 ≤ ζ) (fit : ∀ w z, len (f w z - T w *ᵥ φ z) ≤ ζ * √(v : ℝ)) (b0 : 0 < b) (hb : ζ + Fintype.card d * (Fintype.card k * (2 * D * C)) / √(v : ℝ) ≤ b)
    {R : U × (Fin H → d → ℝ) → ℝ} (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M) (M0 : 0 < M) {best : W → U} (mb : Measurable best) (l0 : 0 < lam) :
    ∃ u, ∫ w, (∫ o, R (best w, o) ∂lived x₀ mact mf v H (w, best w) - ∫ o, R (u, o) ∂lived x₀ mact mf v H (w, u)) ∂ν
      ≤ lam * ∫ w, astray x₀ mact mf (v := v) (H := H) (guess G φ) w u / v ∂ν + owes (Fintype.card k) H M b ζ lam :=
  body_state x₀ mact mf mT mφ G ν hv hT hφ ζ0 fit b0 (fun w z => (far G hv hT hG hφ fit w z).trans (mul_le_mul_of_nonneg_right hb (Real.sqrt_nonneg _))) mR R0 R1 M0 mb l0

/-- What is paid if coordinate `r` of the place shows the pay of each act: what it shows, cut to `[0, c]`. -/
noncomputable def shown (r : d) (c : ℝ) (p : U × (Fin H → d → ℝ)) : ℝ := ∑ i, max 0 (min c (p.2 i r))

include mT mφ in
/-- **The pay unknown too.** Let coordinate `r` of the place show what the act was paid. Then `f w` tells of the pay as of the moves, and it is learned as they are. -/
theorem body_pay [DecidableEq k] [NeZero H] (ν : Measure W) [IsProbabilityMeasure ν] (hv : v ≠ 0) {D C ζ lam c : ℝ} (hT : ∀ w i a, |T w i a| ≤ D) (hφ : ∀ z a, |φ z a| ≤ C)
    (ζ0 : 0 ≤ ζ) (fit : ∀ w z, len (f w z - T w *ᵥ φ z) ≤ ζ * √(v : ℝ)) (b0 : 0 < b) (hb : ∀ w z, len (f w z - G *ᵥ φ z) ≤ b * √(v : ℝ))
    (r : d) (c0 : 0 < c) {best : W → U} (mb : Measurable best) (l0 : 0 < lam) :
    ∃ u, ∫ w, (∫ o, shown r c (best w, o) ∂lived x₀ mact mf v H (w, best w) - ∫ o, shown r c (u, o) ∂lived x₀ mact mf v H (w, u)) ∂ν
      ≤ lam * ∫ w, astray x₀ mact mf (v := v) (H := H) (guess G φ) w u / v ∂ν + owes (Fintype.card k) H (H * c) b ζ lam := by
  have H0 : (0 : ℝ) < H := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne H)
  refine body_state x₀ mact mf mT mφ G ν hv hT hφ ζ0 fit b0 hb (R := shown r c) (by unfold shown; fun_prop) (fun x => sum_nonneg fun i _ => le_max_left _ _) (fun x => ?_) (mul_pos H0 c0) mb l0
  refine (sum_le_sum (g := fun _ => c) fun i _ => max_le c0.le (min_le_left _ _)).trans ?_
  simp

end Body

end OwnMoves
end Bamdp
#print axioms Bamdp.OwnMoves.body_tells
#print axioms Bamdp.OwnMoves.body_state
#print axioms Bamdp.OwnMoves.body_pay
#print axioms Bamdp.OwnMoves.body_bounded
#print axioms Bamdp.OwnMoves.balls_pay
#print axioms Bamdp.OwnMoves.path_nats
#print axioms Bamdp.OwnMoves.path_first
#print axioms Bamdp.OwnMoves.chance_apply
