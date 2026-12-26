import BamdpEnoughBits
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Probability.Moments.SubGaussian

/-!
# A memory costs what its own forecast is wrong by

Worlds may differ in anything, their MOVES too. The agent holds some state, and from it some forecast `Q` of the path a way would live. Nothing is asked of either: not that the state is a belief, not that the forecast is the best one by it.

**`one_state`.** For any law `ν` of the worlds there is one way `u` with

  `mean loss of u ≤ lam · (squared error of the forecast along the path u LIVES) + owes`,
  `owes = M² (1 + 2 K H (2 + H b²)) / (8 lam) + M H ζ / 2 + lam H ζ² / 4`.

Errors are in widths of the chance; `H` acts, pay between `0` and `M` in an episode, `K` keys shared by all that is forecast, no error above `b`, and `ζ` what the keys can't express at one act. So whoever takes the least of `loss - lam · own error` is owed no more than that, with no draw, no width added to a mean and no exact belief.

## Why

* A way that is best in some other world `w'` is tried in the proof only. Its loss is what the forecast tells too little of `w'` on the path told for its own best way, and what it tells too much of `w` on the same way (`first`, `pays`).
* `apart`: in the first of these the world and the path hang on each other. Along the axes of the table of keys they come apart, for a factor `K`, whatever the law of the two is. No inverse, no bound below on the table.
* `shift`: what is met on the told path is met on the lived one, but for the nats between them, which are half the squared errors on the lived path. So errors where the agent never goes are asked for nowhere.

## Limits

* **One state, one episode.** The sum over a life, and that the choice can be made measurably, aren't here.
* `Tells` is assumed: that nats and first-order loss are bounded by the errors act by act. That bodies with unknown moves meet it isn't shown here.
* **The rule isn't yet one an agent can go by**: loss and error are means by the true law of the world given the state. What it may use in their place isn't treated, nor how the least is found.
* Worst case in the prior: of order `√N` over a life where the error summed over it is a log. It is not a bound beside the best agent.
* `H b²` is large while the forecast is far off. That `K`, `H` or `b` are needed isn't shown.
* The misfit costs `M H ζ / 2` in each episode for ever, and is in the lived error besides.

**Not new in kind**, from memory and not looked up: decoupling and the ratio of loss to what is told (Russo and Van Roy; Zhang; Foster et al.), nonlinear control linear in known keys (Kakade et al. 2020), the change of measure of Donsker and Varadhan, Hoeffding's lemma. Read by no one else yet.
-/

set_option linter.unusedSectionVars false
open Finset MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal
namespace Bamdp
namespace OwnForecast

/-! ## Bounded things can be summed -/

lemma tame {X : Type*} [MeasurableSpace X] {μ : Measure X} [IsFiniteMeasure μ] {f : X → ℝ} (mf : Measurable f) {C : ℝ} (hf : ∀ x, |f x| ≤ C) : Integrable f μ :=
  Integrable.of_bound mf.aestronglyMeasurable C (Filter.Eventually.of_forall fun x => by simpa using hf x)

lemma mean_le {X : Type*} [MeasurableSpace X] (μ : Measure X) [IsProbabilityMeasure μ] (f : X → ℝ) (c : ℝ) (h : ∀ x, |f x| ≤ c) : |∫ x, f x ∂μ| ≤ c := by
  simpa using norm_integral_le_of_norm_le_const (μ := μ) (f := f) (C := c) (.of_forall h)

/-! ## To take the way and the world apart -/

section Apart
variable {Ω O ι d k : Type*} [MeasurableSpace Ω] [MeasurableSpace O] [Fintype ι] [Fintype d] [Fintype k] [DecidableEq k]

/-- The square of a length. -/
def sq (x : d → ℝ) : ℝ := x ⬝ᵥ x
lemma sq_nonneg' (x : d → ℝ) : 0 ≤ sq x := Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- A length. -/
noncomputable def len (x : d → ℝ) : ℝ := ‖(WithLp.toLp 2 x : EuclideanSpace ℝ d)‖
lemma len_nonneg (x : d → ℝ) : 0 ≤ len x := norm_nonneg _
lemma len_sq (x : d → ℝ) : len x ^ 2 = sq x := by
  rw [len, EuclideanSpace.norm_sq_eq]; simp [sq, dotProduct, pow_two]
lemma len_sum {J : Type*} (s : Finset J) (c : J → ℝ) (x : J → d → ℝ) : len (∑ j ∈ s, c j • x j) ≤ ∑ j ∈ s, |c j| * len (x j) := by
  unfold len
  rw [WithLp.toLp_sum]
  refine (norm_sum_le _ _).trans (sum_le_sum fun j _ => ?_)
  rw [WithLp.toLp_smul, norm_smul, Real.norm_eq_abs]

variable {S : Matrix k k ℝ} (hS : S.IsHermitian)
/-- The axes of a table. -/
noncomputable def axis (j : k) : k → ℝ := (hS.eigenvectorBasis j).ofLp

lemma axis_eig (j : k) : S *ᵥ axis hS j = hS.eigenvalues j • axis hS j := hS.mulVec_eigenvectorBasis j

lemma axis_sum (x : k → ℝ) : ∑ j, (x ⬝ᵥ axis hS j) • axis hS j = x := by
  have h := hS.eigenvectorBasis.sum_repr (WithLp.toLp 2 x)
  have h2 := congrArg WithLp.ofLp h
  rw [WithLp.ofLp_sum] at h2
  refine Eq.trans (sum_congr rfl fun j _ => ?_) h2
  rw [WithLp.ofLp_smul, hS.eigenvectorBasis.repr_apply_apply]
  congr 1

lemma axis_form (r : k → ℝ) : r ⬝ᵥ S *ᵥ r = ∑ j, hS.eigenvalues j * (r ⬝ᵥ axis hS j) ^ 2 := by
  conv_lhs => rw [← axis_sum hS r, mulVec_sum]
  rw [axis_sum hS r, dotProduct_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [mulVec_smul, axis_eig, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]; ring

variable {τ : Measure (Ω × O)} [IsProbabilityMeasure τ] {φ : ι → O → k → ℝ} (mφ : ∀ i a, Measurable fun o => φ i o a) {C : ℝ} (hφ : ∀ i o a, |φ i o a| ≤ C)

/-- What a law of places tells of each pair of keys. -/
noncomputable def table (τ : Measure (Ω × O)) (φ : ι → O → k → ℝ) : Matrix k k ℝ := fun a b => ∫ x, ∑ i, φ i x.2 a * φ i x.2 b ∂τ

lemma table_symm : (table τ φ).IsHermitian := by
  ext a b; simp only [table, conjTranspose_apply, star_trivial]; congr 1; ext x; exact sum_congr rfl fun i _ => mul_comm _ _

include mφ hφ in
lemma table_form (r : k → ℝ) : ∫ x, ∑ i, (r ⬝ᵥ φ i x.2) ^ 2 ∂τ = r ⬝ᵥ table τ φ *ᵥ r := by
  have hi : ∀ a b, Integrable (fun x : Ω × O => ∑ i, φ i x.2 a * φ i x.2 b) τ := fun a b =>
    integrable_finsetSum _ fun i _ => tame (C := C * C) (by have := mφ i a; have := mφ i b; fun_prop) fun x => by
      rw [abs_mul]; exact mul_le_mul (hφ _ _ _) (hφ _ _ _) (abs_nonneg _) ((abs_nonneg _).trans (hφ i x.2 a))
  have e : ∀ x : Ω × O, ∑ i, (r ⬝ᵥ φ i x.2) ^ 2 = ∑ a, ∑ b, r a * (r b * ∑ i, φ i x.2 a * φ i x.2 b) := fun x => by
    simp only [dotProduct, pow_two, sum_mul_sum]
    rw [sum_comm]; refine sum_congr rfl fun a _ => ?_
    rw [sum_comm]; refine sum_congr rfl fun b _ => ?_
    rw [mul_sum, mul_sum]; exact sum_congr rfl fun i _ => by ring
  simp_rw [e]
  rw [integral_finsetSum _ fun a _ => integrable_finsetSum _ fun b _ => ((hi a b).const_mul _).const_mul _]
  have e2 : r ⬝ᵥ table τ φ *ᵥ r = ∑ a, ∑ b, r a * (r b * table τ φ a b) := by
    change ∑ a, r a * ∑ b, table τ φ a b * r b = _
    exact sum_congr rfl fun a _ => by rw [mul_sum]; exact sum_congr rfl fun b _ => by ring
  rw [e2]
  refine sum_congr rfl fun a _ => ?_
  rw [integral_finsetSum _ fun b _ => ((hi a b).const_mul _).const_mul _]
  exact sum_congr rfl fun b _ => by rw [integral_const_mul, integral_const_mul]; rfl

variable {A : Ω → Matrix d k ℝ} (mA : ∀ i a, Measurable fun w => A w i a) {D : ℝ} (hA : ∀ w i a, |A w i a| ≤ D)

omit [DecidableEq k] in
lemma mulVec_bdd (hA : ∀ w i a, |A w i a| ≤ D) (w : Ω) {x : k → ℝ} {C : ℝ} (hx : ∀ a, |x a| ≤ C) (i : d) : |(A w *ᵥ x) i| ≤ Fintype.card k * (D * C) := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun a _ => ?_).trans (by simp : ∑ _a : k, D * C ≤ _))
  rw [abs_mul]; exact mul_le_mul (hA _ _ _) (hx a) (abs_nonneg _) ((abs_nonneg _).trans (hA w i a))

omit [DecidableEq k] in
lemma sq_bdd {x : d → ℝ} {C : ℝ} (hx : ∀ i, |x i| ≤ C) : |sq x| ≤ Fintype.card d * (C * C) := by
  refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun i _ => ?_).trans (by simp : ∑ _i : d, C * C ≤ _))
  rw [abs_mul]; exact mul_le_mul (hx i) (hx i) (abs_nonneg _) ((abs_nonneg _).trans (hx i))

lemma len_bdd {x : d → ℝ} {C : ℝ} (hx : ∀ i, |x i| ≤ C) : |len x| ≤ 1 + Fintype.card d * (C * C) := by
  have h1 := sq_bdd hx; have h2 := len_sq x; have h3 := len_nonneg x
  rw [abs_of_nonneg (sq_nonneg' x)] at h1
  rw [abs_of_nonneg h3]; nlinarith [sq_nonneg (len x - 1)]

lemma sq_meas {X : Type*} [MeasurableSpace X] {f : X → d → ℝ} (h : ∀ i, Measurable fun x => f x i) : Measurable fun x => sq (f x) := Finset.measurable_sum _ fun i _ => (h i).mul (h i)
lemma len_meas {X : Type*} [MeasurableSpace X] {f : X → d → ℝ} (h : ∀ i, Measurable fun x => f x i) : Measurable fun x => len (f x) := by
  have : (fun x => len (f x)) = fun x => √(sq (f x)) := by ext x; rw [← len_sq, Real.sqrt_sq (len_nonneg _)]
  rw [this]; exact (sq_meas h).sqrt

include mφ hφ mA hA in
/-- **To take apart.** The world `w` and the place `o` may hang on each other in any way. How wrong `A w` is at the places met with it is no more than how wrong it is at places met with ANOTHER world, but for the number of keys. No law of the worlds is asked for, and nothing of how the places come. -/
theorem apart {η : ℝ} (hη : 0 < η) : ∫ x, ∑ i, len (A x.1 *ᵥ φ i x.2) ∂τ ≤ η * Fintype.card ι / 2 * ∫ w, ∫ x, ∑ i, sq (A w *ᵥ φ i x.2) ∂τ ∂τ.fst + Fintype.card k / (2 * η) := by
  have hS : (table τ φ).IsHermitian := table_symm
  set q := axis hS
  set l := hS.eigenvalues
  have l0 : ∀ j, ∫ x, ∑ i, (q j ⬝ᵥ φ i x.2) ^ 2 ∂τ = l j * sq (q j) := fun j => by
    rw [table_form mφ hφ, axis_eig, dotProduct_smul, smul_eq_mul]; rfl
  have q1 : ∀ j, sq (q j) = 1 := fun j => by
    have := hS.eigenvectorBasis.orthonormal.1 j
    rw [← len_sq]; change ‖hS.eigenvectorBasis j‖ ^ 2 = 1; rw [this]; norm_num
  have l1 : ∀ j, 0 ≤ l j := fun j => by
    have := l0 j; rw [q1, mul_one] at this; rw [← this]; exact integral_nonneg fun x => sum_nonneg fun i _ => sq_nonneg _
  -- how wrong along each axis
  have qb : ∀ j a, |q j a| ≤ 1 + 1 := fun j a => by
    have h1 : q j a * q j a ≤ sq (q j) := single_le_sum (f := fun a => q j a * q j a) (fun a _ => mul_self_nonneg _) (mem_univ a)
    rw [q1] at h1; rw [abs_le]; constructor <;> nlinarith
  have mAq : ∀ (x : k → ℝ) (i : d), Measurable fun w => (A w *ᵥ x) i := fun x i => Finset.measurable_sum _ fun a _ => (mA i a).mul_const _
  let g : k → Ω → ℝ := fun j w => sq (A w *ᵥ q j)
  have mg : ∀ j, Measurable (g j) := fun j => sq_meas (mAq _)
  obtain ⟨G, hG⟩ : ∃ G, ∀ j w, |g j w| ≤ G := ⟨_, fun j w => sq_bdd (mulVec_bdd hA w (qb j))⟩
  -- the other world
  have other : ∀ w, ∫ x, ∑ i, sq (A w *ᵥ φ i x.2) ∂τ = ∑ j, l j * g j w := fun w => by
    have hr : ∀ r : d, Integrable (fun x : Ω × O => ∑ i, (A w r ⬝ᵥ φ i x.2) ^ 2) τ := fun r => integrable_finsetSum _ fun i _ =>
      tame (C := (Fintype.card k * (D * C)) ^ 2) (by
        have : Measurable fun x : Ω × O => A w r ⬝ᵥ φ i x.2 := Finset.measurable_sum _ fun a _ => ((mφ i a).comp measurable_snd).const_mul _
        fun_prop) fun x => by
          rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (mulVec_bdd hA w (hφ i x.2) r) 2
    calc _ = ∫ x, ∑ r, ∑ i, (A w r ⬝ᵥ φ i x.2) ^ 2 ∂τ := integral_congr_ae (.of_forall fun x => by
            simp only [sq, dotProduct, mulVec, pow_two]; exact sum_comm)
      _ = ∑ r, ∑ j, l j * (A w r ⬝ᵥ q j) ^ 2 := by
            rw [integral_finsetSum _ fun r _ => hr r]
            exact sum_congr rfl fun r _ => by rw [table_form mφ hφ, axis_form hS]
      _ = _ := by rw [sum_comm]; exact sum_congr rfl fun j _ => by simp only [g, sq, dotProduct, mulVec, mul_sum, pow_two]
  have gi : ∀ j, Integrable (g j) τ.fst := fun j => tame (mg j) (hG j)
  have rhs : ∫ w, ∫ x, ∑ i, sq (A w *ᵥ φ i x.2) ∂τ ∂τ.fst = ∑ j, l j * ∫ w, g j w ∂τ.fst := by
    simp_rw [other]; rw [integral_finsetSum _ fun j _ => (gi j).const_mul _]; exact sum_congr rfl fun j _ => integral_const_mul _ _
  have fst : ∀ j, ∫ x, g j x.1 ∂τ = ∫ w, g j w ∂τ.fst := fun j => by
    rw [Measure.fst, integral_map measurable_fst.aemeasurable (mg j).aestronglyMeasurable]
  rw [rhs]
  -- a little more than each length of an axis
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  set Y := η * Fintype.card ι / 2 * ∑ j, ∫ w, g j w ∂τ.fst with hY
  have Y0 : 0 ≤ Y := mul_nonneg (by positivity) (sum_nonneg fun j _ => integral_nonneg fun w => sq_nonneg' _)
  obtain ⟨ε, ε0, hε⟩ : ∃ ε : ℝ, 0 < ε ∧ ε * Y ≤ δ := ⟨δ / (Y + 1), by positivity, by rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith⟩
  have t0 : ∀ j, 0 < l j + ε := fun j => by linarith [l1 j]
  have point : ∀ x : Ω × O, ∑ i, len (A x.1 *ᵥ φ i x.2) ≤ ∑ j, (η * Fintype.card ι * (l j + ε) / 2 * g j x.1 + (2 * η * (l j + ε))⁻¹ * ∑ i, (q j ⬝ᵥ φ i x.2) ^ 2) := fun x => by
    have h1 : ∀ i, len (A x.1 *ᵥ φ i x.2) ≤ ∑ j, (η * (l j + ε) / 2 * g j x.1 + (2 * η * (l j + ε))⁻¹ * (q j ⬝ᵥ φ i x.2) ^ 2) := fun i => by
      have e : A x.1 *ᵥ φ i x.2 = ∑ j, (φ i x.2 ⬝ᵥ q j) • (A x.1 *ᵥ q j) := by
        conv_lhs => rw [← axis_sum hS (φ i x.2), mulVec_sum]
        exact sum_congr rfl fun j _ => mulVec_smul _ _ _
      rw [e]
      refine (len_sum _ _ _).trans (sum_le_sum fun j _ => ?_)
      have h2 : g j x.1 = len (A x.1 *ᵥ q j) ^ 2 := (len_sq _).symm
      rw [h2, dotProduct_comm (φ i x.2), ← sq_abs (q j ⬝ᵥ φ i x.2)]
      set a := |q j ⬝ᵥ φ i x.2|; set b := len (A x.1 *ᵥ q j); set t := η * (l j + ε) with ht
      have tp : 0 < t := mul_pos hη (t0 j)
      have h3 : t / 2 * b ^ 2 + (2 * t)⁻¹ * a ^ 2 - a * b = (t * b - a) ^ 2 / (2 * t) := by field_simp; ring
      have h4 : 0 ≤ (t * b - a) ^ 2 / (2 * t) := by positivity
      rw [mul_assoc 2 η, ← ht]; linarith
    refine (sum_le_sum fun i _ => h1 i).trans (le_of_eq ?_)
    rw [sum_comm]; refine sum_congr rfl fun j _ => ?_
    rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← mul_sum]; ring
  have ci : ∀ j, Integrable (fun x : Ω × O => ∑ i, (q j ⬝ᵥ φ i x.2) ^ 2) τ := fun j => integrable_finsetSum _ fun i _ =>
    tame (C := (Fintype.card k * (2 * C)) ^ 2) (by
      have : Measurable fun x : Ω × O => q j ⬝ᵥ φ i x.2 := Finset.measurable_sum _ fun a _ => ((mφ i a).comp measurable_snd).const_mul _
      fun_prop) fun x => by
        rw [abs_pow]; refine pow_le_pow_left₀ (abs_nonneg _) ((abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun a _ => ?_).trans (by simp : ∑ _a : k, 2 * C ≤ _))) 2
        rw [abs_mul]; exact mul_le_mul ((qb j a).trans (by norm_num)) (hφ i x.2 a) (abs_nonneg _) (by norm_num)
  have gi' : ∀ j, Integrable (fun x : Ω × O => g j x.1) τ := fun j => tame ((mg j).comp measurable_fst) fun x => hG j x.1
  have ti : ∀ j, Integrable (fun x : Ω × O => η * Fintype.card ι * (l j + ε) / 2 * g j x.1 + (2 * η * (l j + ε))⁻¹ * ∑ i, (q j ⬝ᵥ φ i x.2) ^ 2) τ := fun j => ((gi' j).const_mul _).add ((ci j).const_mul _)
  have li : Integrable (fun x : Ω × O => ∑ i, len (A x.1 *ᵥ φ i x.2)) τ := integrable_finsetSum _ fun i _ =>
    tame (len_meas fun r => Finset.measurable_sum _ fun a _ => ((mA r a).comp measurable_fst).mul ((mφ i a).comp measurable_snd)) fun x => len_bdd (mulVec_bdd hA x.1 (hφ i x.2))
  refine (integral_mono li (integrable_finsetSum _ fun j _ => ti j) point).trans ?_
  rw [integral_finsetSum _ fun j _ => ti j]
  have each : ∀ j, ∫ x, (η * Fintype.card ι * (l j + ε) / 2 * g j x.1 + (2 * η * (l j + ε))⁻¹ * ∑ i, (q j ⬝ᵥ φ i x.2) ^ 2) ∂τ ≤ η * Fintype.card ι / 2 * (l j * ∫ w, g j w ∂τ.fst) + ε * (η * Fintype.card ι / 2 * ∫ w, g j w ∂τ.fst) + 1 / (2 * η) := fun j => by
    rw [integral_add ((gi' j).const_mul _) ((ci j).const_mul _), integral_const_mul, integral_const_mul, l0, q1, mul_one, fst]
    have : (2 * η * (l j + ε))⁻¹ * l j ≤ 1 / (2 * η) := by
      rw [inv_mul_le_iff₀ (by have := t0 j; positivity)]; have := l1 j; field_simp; linarith
    nlinarith
  refine (sum_le_sum fun j _ => each j).trans ?_
  rw [sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, ← mul_sum, sum_const, card_univ, nsmul_eq_mul, ← hY]
  have : (Fintype.card k : ℝ) * (1 / (2 * η)) = Fintype.card k / (2 * η) := by ring
  linarith

end Apart
/-! ## From the path of one law to the path of another -/

section Shift
variable {O : Type*} [MeasurableSpace O] {P Q : Measure O} [IsProbabilityMeasure P] [IsProbabilityMeasure Q] {D : ℝ}

/-- `P` tells at most `D` nats against `Q`: the form of it that is used (Donsker and Varadhan's side of the divergence). -/
def Within (P Q : Measure O) (D : ℝ) : Prop := ∀ V : O → ℝ, Measurable V → (∃ C, ∀ o, |V o| ≤ C) → Real.exp (∫ o, V o ∂P - D) ≤ ∫ o, Real.exp (V o) ∂Q

lemma exp_tame {V : O → ℝ} (mV : Measurable V) {C : ℝ} (hV : ∀ o, |V o| ≤ C) : Integrable (fun o => Real.exp (V o)) Q :=
  tame (C := Real.exp C) (Real.measurable_exp.comp mV) fun o => by rw [abs_of_pos (Real.exp_pos _)]; exact Real.exp_le_exp.2 ((le_abs_self _).trans (hV o))

/-- **What is met by the told path is met by the lived one**, but for a factor and the nats between them. -/
theorem shift (h : Within P Q D) {G : O → ℝ} (mG : Measurable G) (G0 : ∀ o, 0 ≤ G o) (G1 : ∀ o, G o ≤ 1) : ∫ o, G o ∂Q ≤ 2 * (∫ o, G o ∂P + D) := by
  have hb : ∀ o, |G o| ≤ 1 := fun o => by rw [abs_of_nonneg (G0 o)]; exact G1 o
  have h1 := h (fun o => -G o) mG.neg ⟨1, fun o => by rw [abs_neg]; exact hb o⟩
  rw [integral_neg] at h1
  have h2 : ∀ o, Real.exp (-G o) ≤ 1 - G o / 2 := fun o => by
    have g0 := G0 o; have g1 := G1 o
    have h3 : Real.exp (-G o) * (1 + G o) ≤ 1 := by
      rw [Real.exp_neg, inv_mul_le_iff₀ (Real.exp_pos _), mul_one, add_comm]; exact Real.add_one_le_exp _
    have h4 : 1 ≤ (1 - G o / 2) * (1 + G o) := by nlinarith
    exact le_of_mul_le_mul_right (h3.trans h4) (by linarith)
  have h5 : ∫ o, Real.exp (-G o) ∂Q ≤ 1 - (∫ o, G o ∂Q) / 2 := by
    refine (integral_mono (exp_tame (V := fun o => -G o) mG.neg (C := 1) (fun o => by rw [abs_neg]; exact hb o)) ((integrable_const _).sub ((tame mG hb).div_const 2)) h2).trans (le_of_eq ?_)
    change ∫ o, (1 - G o / 2) ∂Q = _
    rw [integral_sub (integrable_const _) ((tame mG hb).div_const 2), integral_div]; simp
  have h6 := Real.add_one_le_exp (-(∫ o, G o ∂P) - D)
  linarith

lemma log_mean {R : O → ℝ} (mR : Measurable R) {M : ℝ} (R0 : ∀ o, 0 ≤ R o) (R1 : ∀ o, R o ≤ M) (t : ℝ) : ∫ o, Real.exp (t * R o) ∂Q ≤ Real.exp (t * ∫ o, R o ∂Q + t ^ 2 * M ^ 2 / 8) := by
  have h := (hasSubgaussianMGF_of_mem_Icc (μ := Q) (a := 0) (b := M) mR.aemeasurable (.of_forall fun o => ⟨R0 o, R1 o⟩)).mgf_le t
  rw [mgf] at h
  have e : ∀ o, Real.exp (t * R o) = Real.exp (t * ∫ o, R o ∂Q) * Real.exp (t * (R o - ∫ o, R o ∂Q)) := fun o => by rw [← Real.exp_add]; congr 1; ring
  simp_rw [e]
  rw [integral_const_mul, Real.exp_add]
  refine mul_le_mul_of_nonneg_left (h.trans (le_of_eq ?_)) (Real.exp_pos _).le
  congr 1
  have M0 : 0 ≤ M := by
    obtain ⟨o⟩ : Nonempty O := by
      by_contra hn; rw [not_nonempty_iff] at hn
      have := measure_univ (μ := Q); simp [Set.univ_eq_empty_iff.2 hn] at this
    exact (R0 o).trans (R1 o)
  push_cast; rw [Real.norm_eq_abs, sub_zero, abs_of_nonneg M0]; ring

/-- What a pay between `0` and `M` comes to by two laws. -/
theorem pays (h : Within P Q D) {R : O → ℝ} (mR : Measurable R) {M : ℝ} (R0 : ∀ o, 0 ≤ R o) (R1 : ∀ o, R o ≤ M) {t : ℝ} (ht : 0 < t) :
    |∫ o, R o ∂Q - ∫ o, R o ∂P| ≤ D / t + t * M ^ 2 / 8 := by
  have hb : ∀ o, |R o| ≤ M := fun o => by rw [abs_of_nonneg (R0 o)]; exact R1 o
  have key : ∀ s : ℝ, s * ∫ o, R o ∂P - D ≤ s * ∫ o, R o ∂Q + s ^ 2 * M ^ 2 / 8 := fun s => by
    have h1 := h (fun o => s * R o) (mR.const_mul s) ⟨|s| * M, fun o => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hb o) (abs_nonneg _)⟩
    rw [integral_const_mul] at h1
    exact Real.exp_le_exp.1 (h1.trans (log_mean mR R0 R1 s))
  have h1 := key t; have h2 := key (-t)
  have e : D / t + t * M ^ 2 / 8 = (D + t ^ 2 * M ^ 2 / 8) / t := by field_simp
  rw [e, le_div_iff₀ ht, ← abs_of_pos ht, ← abs_mul, abs_of_pos ht, abs_le]
  constructor <;> nlinarith

end Shift

/-! ## One state, one forecast, any belief -/

section One
variable {W U O ι d k : Type*} [MeasurableSpace W] [MeasurableSpace U] [MeasurableSpace O] [Fintype ι] [Fintype d] [Fintype k]
variable (P : Kernel (W × U) O) [IsMarkovKernel P] (Q : Kernel U O) [IsMarkovKernel Q]

/-- **How wrong the forecast is along the path that is lived**: at each of the acts of an episode, squared, in widths of the chance, by the way `u` in the world `w`. -/
noncomputable def off (e : W → ι → U × O → d → ℝ) (w : W) (u : U) : ℝ := ∫ o, ∑ i, sq (e w i (u, o)) ∂P (w, u)

/-- What the way `u` earns in the world `w`. -/
noncomputable def earns (R : U × O → ℝ) (w : W) (u : U) : ℝ := ∫ o, R (u, o) ∂P (w, u)

/-- What a forecast must be to be judged here. `Q u` is the path it tells for the way `u`, `e` how far it is off at each act.
* `nats`: the lived path tells no more against the told one than half the squares of the errors on it.
* `first`: what is earned beyond the told is no more than the errors on the TOLD path make it, `M / 2` each.
Both hold for acts that follow each other with chance of any kind (`BamdpOwnMoves`). -/
structure Tells (R : U × O → ℝ) (M : ℝ) (e : W → ι → U × O → d → ℝ) : Prop where
  nats : ∀ w u, Within (P (w, u)) (Q u) (off P e w u / 2)
  first : ∀ w u, earns P R w u - ∫ o, R (u, o) ∂Q u ≤ M / 2 * ∫ o, ∑ i, len (e w i (u, o)) ∂Q u

variable {P Q} {R : U × O → ℝ} {M b ζ C D lam : ℝ} {e : W → ι → U × O → d → ℝ} {A : W → Matrix d k ℝ} {φ : ι → U × O → k → ℝ} {best : W → U}

/-- What is owed beside the errors: `K` keys, `H` acts, errors of `b` widths at most, a misfit `ζ`. -/
noncomputable def owes (K H M b ζ lam : ℝ) : ℝ := M ^ 2 * (1 + 2 * K * H * (2 + H * b ^ 2)) / (8 * lam) + M * H * ζ / 2 + lam * H * ζ ^ 2 / 4

theorem one_state [DecidableEq k] [Nonempty ι] (ν : Measure W) [IsProbabilityMeasure ν] (hT : Tells P Q R M e)
    (mR : Measurable R) (R0 : ∀ x, 0 ≤ R x) (R1 : ∀ x, R x ≤ M) (M0 : 0 < M)
    (me : ∀ i r, Measurable fun x : W × (U × O) => e x.1 i x.2 r) (he : ∀ w i x, sq (e w i x) ≤ b ^ 2) (b0 : 0 < b)
    (mφ : ∀ i a, Measurable fun x => φ i x a) (hφ : ∀ i x a, |φ i x a| ≤ C) (mA : ∀ i a, Measurable fun w => A w i a) (hA : ∀ w i a, |A w i a| ≤ D)
    (ζ0 : 0 ≤ ζ) (fit : ∀ w i x, len (e w i x - A w *ᵥ φ i x) ≤ ζ) (mb : Measurable best) (l0 : 0 < lam) :
    ∃ u, ∫ w, (earns P R w (best w) - earns P R w u) ∂ν ≤ lam * ∫ w, off P e w u ∂ν + owes (Fintype.card k) (Fintype.card ι) M b ζ lam := by
  set H : ℝ := (Fintype.card ι : ℝ) with hH
  have H1 : 1 ≤ H := by rw [hH]; exact_mod_cast Fintype.card_pos
  set K : ℝ := (Fintype.card k : ℝ) with hK
  -- all that is met is bounded and can be measured
  have lb : ∀ w i x, len (e w i x) ≤ b := fun w i x => by
    have := he w i x; rw [← len_sq] at this; exact (abs_le_of_sq_le_sq' this b0.le).2
  let s : W × (U × O) → ℝ := fun x => ∑ i, sq (e x.1 i x.2)
  let l : W × (U × O) → ℝ := fun x => ∑ i, len (e x.1 i x.2)
  have ms : Measurable s := Finset.measurable_sum _ fun i _ => sq_meas (me i)
  have ml : Measurable l := Finset.measurable_sum _ fun i _ => len_meas (me i)
  have s0 : ∀ x, 0 ≤ s x := fun x => sum_nonneg fun i _ => sq_nonneg' _
  have s1 : ∀ x, s x ≤ H * b ^ 2 := fun x => (sum_le_sum fun i _ => he _ _ _).trans (by simp [hH])
  have l0' : ∀ x, 0 ≤ l x := fun x => sum_nonneg fun i _ => len_nonneg _
  have l1 : ∀ x, l x ≤ H * b := fun x => (sum_le_sum fun i _ => lb _ _ _).trans (by simp [hH])
  have sa : ∀ x, |s x| ≤ H * b ^ 2 := fun x => by rw [abs_of_nonneg (s0 x)]; exact s1 x
  have la : ∀ x, |l x| ≤ H * b := fun x => by rw [abs_of_nonneg (l0' x)]; exact l1 x
  -- lived and told means
  have moff : Measurable fun x : W × U => off P e x.1 x.2 := (StronglyMeasurable.integral_kernel_prod_right' (κ := P) (f := fun q : (W × U) × O => s (q.1.1, (q.1.2, q.2))) (ms.comp (by fun_prop)).stronglyMeasurable).measurable
  have mearn : Measurable fun x : W × U => earns P R x.1 x.2 := (StronglyMeasurable.integral_kernel_prod_right' (κ := P) (f := fun q : (W × U) × O => R (q.1.2, q.2)) (mR.comp (by fun_prop)).stronglyMeasurable).measurable
  have boff : ∀ w u, |off P e w u| ≤ H * b ^ 2 := fun w u => mean_le _ (fun o => s (w, (u, o))) _ fun o => sa _
  have bearn : ∀ w u, |earns P R w u| ≤ M := fun w u => mean_le _ (fun o => R (u, o)) _ fun o => by rw [abs_of_nonneg (R0 _)]; exact R1 _
  let J : U → ℝ := fun u => ∫ o, R (u, o) ∂Q u
  have mJ : Measurable J := (StronglyMeasurable.integral_kernel_prod_right' (κ := Q) (f := R) mR.stronglyMeasurable).measurable
  have bJ : ∀ u, |J u| ≤ M := fun u => mean_le _ (fun o => R (u, o)) _ fun o => by rw [abs_of_nonneg (R0 _)]; exact R1 _
  -- errors of the world `w` on the path told for the way `u`
  let S : W × U → ℝ := fun x => ∫ o, s (x.1, (x.2, o)) ∂Q x.2
  let L : W × U → ℝ := fun x => ∫ o, l (x.1, (x.2, o)) ∂Q x.2
  have mS : Measurable S := (StronglyMeasurable.integral_kernel_prod_right' (κ := Q.comap Prod.snd measurable_snd) (f := fun q : (W × U) × O => s (q.1.1, (q.1.2, q.2))) (ms.comp (by fun_prop)).stronglyMeasurable).measurable
  have mL : Measurable L := (StronglyMeasurable.integral_kernel_prod_right' (κ := Q.comap Prod.snd measurable_snd) (f := fun q : (W × U) × O => l (q.1.1, (q.1.2, q.2))) (ml.comp (by fun_prop)).stronglyMeasurable).measurable
  have bS : ∀ x, |S x| ≤ H * b ^ 2 := fun x => mean_le _ (fun o => s (x.1, (x.2, o))) _ fun o => sa _
  have bL : ∀ x, |L x| ≤ H * b := fun x => mean_le _ (fun o => l (x.1, (x.2, o))) _ fun o => la _
  -- the told path and the lived one
  have hs : ∀ w u, S (w, u) ≤ (2 + H * b ^ 2) * off P e w u := fun w u => by
    have hc : 0 < H * b ^ 2 := by positivity
    have h := shift (hT.nats w u) (G := fun o => s (w, (u, o)) / (H * b ^ 2)) ((ms.comp (by fun_prop)).div_const _) (fun o => div_nonneg (s0 _) hc.le) fun o => (div_le_one hc).2 (s1 _)
    rw [integral_div, integral_div] at h
    change S (w, u) / (H * b ^ 2) ≤ 2 * (off P e w u / (H * b ^ 2) + off P e w u / 2) at h
    rw [div_le_iff₀ hc] at h
    refine h.trans (le_of_eq ?_); field_simp
  -- the law of a world and the path told for its own best way
  let κ : Kernel W (U × O) := (Kernel.id ×ₖ Q).comap best mb
  let τ : Measure (W × (U × O)) := ν ⊗ₘ κ
  have hκ : ∀ (w : W) {f : U × O → ℝ}, Measurable f → ∫ x, f x ∂κ w = ∫ o, f (best w, o) ∂Q (best w) := fun w f mf => by
    change ∫ x, f x ∂(Kernel.id ×ₖ Q) (best w) = _
    rw [Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod, integral_map (by fun_prop) mf.aestronglyMeasurable]
  have hτ : ∀ {f : W × (U × O) → ℝ}, Measurable f → (∃ c, ∀ x, |f x| ≤ c) → ∫ x, f x ∂τ = ∫ w, ∫ o, f (w, (best w, o)) ∂Q (best w) ∂ν := fun {f} mf ⟨c, hc⟩ => by
    rw [Measure.integral_compProd (tame mf hc)]
    exact integral_congr_ae (.of_forall fun w => hκ w (f := fun y => f (w, y)) (by fun_prop))
  have τf : τ.fst = ν := Measure.fst_compProd _ _
  -- taken apart
  set η : ℝ := lam / (M * H * (2 + H * b ^ 2)) with hη
  have Y0 : 0 < 2 + H * b ^ 2 := by positivity
  have η0 : 0 < η := by positivity
  have hap := apart (τ := τ) mφ hφ mA hA η0
  rw [τf, ← hH, ← hK] at hap
  have mAφ : ∀ i r, Measurable fun x : W × (U × O) => (A x.1 *ᵥ φ i x.2) r := fun i r => Finset.measurable_sum _ fun a _ => ((mA r a).comp measurable_fst).mul ((mφ i a).comp measurable_snd)
  have bAφ : ∀ w i x r, |(A w *ᵥ φ i x) r| ≤ K * (D * C) := fun w i x r => mulVec_bdd hA w (hφ i x) r
  have tri : ∀ w i x, len (e w i x) ≤ len (A w *ᵥ φ i x) + ζ := fun w i x => by
    have h := norm_add_le (WithLp.toLp 2 (A w *ᵥ φ i x) : EuclideanSpace ℝ d) (WithLp.toLp 2 (e w i x - A w *ᵥ φ i x))
    rw [← WithLp.toLp_add, add_sub_cancel] at h
    exact h.trans (by have := fit w i x; unfold len at this ⊢; linarith)
  have tri' : ∀ w i x, len (A w *ᵥ φ i x) ≤ len (e w i x) + ζ := fun w i x => by
    have h := norm_sub_le (WithLp.toLp 2 (e w i x) : EuclideanSpace ℝ d) (WithLp.toLp 2 (e w i x - A w *ᵥ φ i x))
    rw [← WithLp.toLp_sub, sub_sub_cancel] at h
    exact h.trans (by have := fit w i x; unfold len at this ⊢; linarith)
  have squares : ∀ w i x, sq (A w *ᵥ φ i x) ≤ 2 * sq (e w i x) + 2 * ζ ^ 2 := fun w i x => by
    rw [← len_sq, ← len_sq]; have h1 := tri' w i x; have h2 := len_nonneg (A w *ᵥ φ i x); have h3 := len_nonneg (e w i x)
    nlinarith [sq_nonneg (len (e w i x) - ζ)]
  -- first order: each world on the path told for its own best way
  have hfirst : ∫ w, L (w, best w) ∂ν ≤ H * ζ + (η * H / 2 * ∫ w', ∫ x, ∑ i, sq (A w' *ᵥ φ i x.2) ∂τ ∂ν + K / (2 * η)) := by
    have e1 : ∫ w, L (w, best w) ∂ν = ∫ x, l x ∂τ := (hτ ml ⟨_, la⟩).symm
    rw [e1]
    have hi : Integrable (fun x : W × (U × O) => ∑ i, len (A x.1 *ᵥ φ i x.2)) τ := integrable_finsetSum _ fun i _ => tame (len_meas (mAφ i)) fun x => len_bdd (bAφ x.1 i x.2)
    refine (integral_mono (tame ml la) ((integrable_const (H * ζ)).add hi) fun x => ?_).trans ?_
    · refine (sum_le_sum fun i _ => tri x.1 i x.2).trans (le_of_eq ?_)
      simp only [Pi.add_apply]; rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← hH]; ring
    · simp only [Pi.add_apply]
      rw [integral_add (integrable_const _) hi]; simp only [integral_const, probReal_univ, one_smul]; linarith
  have hsecond : ∫ w', ∫ x, ∑ i, sq (A w' *ᵥ φ i x.2) ∂τ ∂ν ≤ 2 * ∫ w', ∫ w, S (w', best w) ∂ν ∂ν + 2 * H * ζ ^ 2 := by
    have mi : Measurable fun w' => ∫ x, ∑ i, sq (A w' *ᵥ φ i x.2) ∂τ := by
      have : Measurable fun q : W × (W × (U × O)) => ∑ i, sq (A q.1 *ᵥ φ i q.2.2) := Finset.measurable_sum _ fun i _ => sq_meas fun r => (mAφ i r).comp (g := fun x : W × (U × O) => (A x.1 *ᵥ φ i x.2) r) (f := fun q : W × (W × (U × O)) => (q.1, q.2.2)) (by fun_prop)
      exact (this.stronglyMeasurable.integral_prod_right' (ν := τ)).measurable
    have hb : ∀ w' x, |∑ i, sq (A w' *ᵥ φ i x)| ≤ H * (Fintype.card d * (K * (D * C) * (K * (D * C)))) := fun w' x =>
      (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun i _ => sq_bdd (bAφ w' i x)).trans (by simp [hH]))
    have mSb : Measurable fun q : W × W => S (q.1, best q.2) := mS.comp (by fun_prop)
    have h1 : ∀ w', ∫ x, ∑ i, sq (A w' *ᵥ φ i x.2) ∂τ ≤ 2 * ∫ w, S (w', best w) ∂ν + 2 * H * ζ ^ 2 := fun w' => by
      have ms' : Measurable fun x : W × (U × O) => s (w', x.2) := ms.comp (by fun_prop)
      have e2 : ∫ w, S (w', best w) ∂ν = ∫ x, s (w', x.2) ∂τ := (hτ (f := fun x => s (w', x.2)) ms' ⟨_, fun x => sa _⟩).symm
      rw [e2]
      have hi1 : Integrable (fun x : W × (U × O) => ∑ i, sq (A w' *ᵥ φ i x.2)) τ := tame (Finset.measurable_sum _ fun i _ => sq_meas fun r => (mAφ i r).comp (g := fun x : W × (U × O) => (A x.1 *ᵥ φ i x.2) r) (f := fun x : W × (U × O) => (w', x.2)) (by fun_prop)) fun x => hb w' x.2
      refine (integral_mono hi1 (((tame ms' fun x => sa _).const_mul 2).add (integrable_const (2 * H * ζ ^ 2))) fun x => ?_).trans ?_
      · refine (sum_le_sum fun i _ => squares w' i x.2).trans (le_of_eq ?_)
        simp only [Pi.add_apply, s]; rw [sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, ← hH, mul_sum]; ring
      · simp only [Pi.add_apply]
        rw [integral_add ((tame ms' fun x => sa _).const_mul 2) (integrable_const _), integral_const_mul]; simp
    have mi2 : Measurable fun w' => ∫ w, S (w', best w) ∂ν := (mSb.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable
    have hi2 : Integrable (fun w' => ∫ w, S (w', best w) ∂ν) ν := tame mi2 fun w' => mean_le _ (fun w => S (w', best w)) _ fun w => bS _
    refine (integral_mono (tame mi fun w' => mean_le _ (fun x : W × (U × O) => ∑ i, sq (A w' *ᵥ φ i x.2)) _ fun x => hb w' x.2) ((hi2.const_mul 2).add (integrable_const (2 * H * ζ ^ 2))) h1).trans ?_
    simp only [Pi.add_apply]
    rw [integral_add (hi2.const_mul 2) (integrable_const _), integral_const_mul]; simp
  -- another world on that path, and on its own
  let E : ℝ := ∫ w', ∫ w, off P e w (best w') ∂ν ∂ν
  have moff2 : Measurable fun q : W × W => off P e q.2 (best q.1) := moff.comp (f := fun q : W × W => (q.2, best q.1)) (by fun_prop)
  have ioff : Integrable (fun q : W × W => off P e q.2 (best q.1)) (ν.prod ν) := tame moff2 fun q => boff _ _
  have hthird : ∫ w', ∫ w, S (w', best w) ∂ν ∂ν ≤ (2 + H * b ^ 2) * E := by
    have mSb : Measurable fun q : W × W => S (q.2, best q.1) := mS.comp (by fun_prop)
    have iS : Integrable (fun q : W × W => S (q.2, best q.1)) (ν.prod ν) := tame mSb fun q => bS _
    have e3 : ∫ w', ∫ w, S (w', best w) ∂ν ∂ν = ∫ q, S (q.2, best q.1) ∂ν.prod ν := (integral_prod_symm _ iS).symm
    have e4 : E = ∫ q, off P e q.2 (best q.1) ∂ν.prod ν := (integral_prod _ ioff).symm
    rw [e3, e4, ← integral_const_mul]
    exact integral_mono iS (ioff.const_mul _) fun q => hs _ _
  -- both together, in the mean over the way
  have mb2 : Measurable fun w => earns P R w (best w) := mearn.comp (f := fun w => (w, best w)) (by fun_prop)
  have ib2 : Integrable (fun w => earns P R w (best w)) ν := tame mb2 fun w => bearn _ _
  let F : W → ℝ := fun w' => ∫ w, (earns P R w (best w) - earns P R w (best w')) ∂ν - lam * ∫ w, off P e w (best w') ∂ν
  have ie : ∀ u, Integrable (fun w => earns P R w u) ν := fun u => tame (mearn.comp (f := fun w => (w, u)) (by fun_prop)) fun w => bearn _ _
  have io : ∀ u, Integrable (fun w => off P e w u) ν := fun u => tame (moff.comp (f := fun w => (w, u)) (by fun_prop)) fun w => boff _ _
  have Fle : ∀ w', F w' ≤ ∫ w, earns P R w (best w) ∂ν - J (best w') - lam / 2 * ∫ w, off P e w (best w') ∂ν + M ^ 2 / (8 * lam) := fun w' => by
    have h1 : ∫ w, (J (best w') - earns P R w (best w')) ∂ν ≤ ∫ w, (lam / 2 * off P e w (best w') + M ^ 2 / (8 * lam)) ∂ν :=
      integral_mono ((integrable_const _).sub (ie _)) (((io _).const_mul _).add (integrable_const _)) fun w => by
        have h2 := (abs_le.1 (pays (hT.nats w (best w')) (R := fun o => R (best w', o)) (mR.comp (by fun_prop)) (fun o => R0 _) (fun o => R1 _) (inv_pos.2 l0))).2
        change J (best w') - earns P R w (best w') ≤ _ at h2
        refine h2.trans (le_of_eq ?_); field_simp
    rw [integral_sub (integrable_const _) (ie _), integral_add ((io _).const_mul _) (integrable_const _), integral_const_mul] at h1
    simp only [integral_const, probReal_univ, one_smul] at h1
    change ∫ w, (earns P R w (best w) - earns P R w (best w')) ∂ν - lam * ∫ w, off P e w (best w') ∂ν ≤ _
    rw [integral_sub ib2 (ie _)]; linarith
  have iE : Integrable (fun w' => ∫ w, off P e w (best w') ∂ν) ν := tame (moff2.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable fun w' => mean_le _ (fun w => off P e w (best w')) _ fun w => boff _ _
  have mearn2 : Measurable fun q : W × W => earns P R q.2 (best q.1) := mearn.comp (f := fun q : W × W => (q.2, best q.1)) (by fun_prop)
  have iEa : Integrable (fun w' => ∫ w, earns P R w (best w') ∂ν) ν := tame (mearn2.stronglyMeasurable.integral_prod_right' (ν := ν)).measurable fun w' => mean_le _ (fun w => earns P R w (best w')) _ fun w => bearn _ _
  have iF : Integrable F ν := by
    have : F = fun w' => ∫ w, earns P R w (best w) ∂ν - ∫ w, earns P R w (best w') ∂ν - lam * ∫ w, off P e w (best w') ∂ν := by
      ext w'; change ∫ w, (earns P R w (best w) - earns P R w (best w')) ∂ν - _ = _; rw [integral_sub ib2 (ie _)]
    rw [this]; exact ((integrable_const _).sub iEa).sub (iE.const_mul _)
  have iJ : Integrable (fun w' => J (best w')) ν := tame (mJ.comp mb) fun w => bJ _
  have iL : Integrable (fun w => L (w, best w)) ν := tame (mL.comp (by fun_prop)) fun w => bL _
  have total : ∫ w', F w' ∂ν ≤ owes K H M b ζ lam := by
    have i1 : Integrable (fun w' => ∫ w, earns P R w (best w) ∂ν - J (best w')) ν := (integrable_const _).sub iJ
    have i2 : Integrable (fun w' => ∫ w, earns P R w (best w) ∂ν - J (best w') - lam / 2 * ∫ w, off P e w (best w') ∂ν) ν := i1.sub (iE.const_mul (lam / 2))
    have h1 : ∫ w', F w' ∂ν ≤ ∫ w', (∫ w, earns P R w (best w) ∂ν - J (best w') - lam / 2 * ∫ w, off P e w (best w') ∂ν + M ^ 2 / (8 * lam)) ∂ν := integral_mono iF (i2.add (integrable_const _)) Fle
    rw [integral_add i2 (integrable_const _), integral_sub i1 (iE.const_mul _), integral_sub (integrable_const _) iJ, integral_const_mul] at h1
    simp only [integral_const, probReal_univ, one_smul] at h1
    have h2 : ∫ w, earns P R w (best w) ∂ν - ∫ w, J (best w) ∂ν ≤ M / 2 * ∫ w, L (w, best w) ∂ν := by
      rw [← integral_sub ib2 iJ, ← integral_const_mul]
      exact integral_mono (ib2.sub iJ) (iL.const_mul _) fun w => hT.first w (best w)
    have h3 : ∫ w, L (w, best w) ∂ν ≤ H * ζ + (η * H / 2 * (2 * ((2 + H * b ^ 2) * E) + 2 * H * ζ ^ 2) + K / (2 * η)) := by
      refine hfirst.trans ?_
      have := hsecond.trans (add_le_add (mul_le_mul_of_nonneg_left hthird zero_le_two) le_rfl)
      have := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ η * H / 2)
      linarith
    have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ M / 2)
    have e5 : M / 2 * (H * ζ + (η * H / 2 * (2 * ((2 + H * b ^ 2) * E) + 2 * H * ζ ^ 2) + K / (2 * η))) = lam / 2 * E + (M * H * ζ / 2 + lam * H * ζ ^ 2 / (2 * (2 + H * b ^ 2)) + M ^ 2 * K * H * (2 + H * b ^ 2) / (4 * lam)) := by
      rw [hη]; field_simp; ring
    have h6 : lam * H * ζ ^ 2 / (2 * (2 + H * b ^ 2)) ≤ lam * H * ζ ^ 2 / 4 := by
      refine div_le_div_of_nonneg_left (by positivity) (by norm_num) ?_; nlinarith [mul_pos (by linarith : 0 < H) (pow_pos b0 2)]
    have e7 : owes K H M b ζ lam = M ^ 2 / (8 * lam) + M ^ 2 * K * H * (2 + H * b ^ 2) / (4 * lam) + M * H * ζ / 2 + lam * H * ζ ^ 2 / 4 := by unfold owes; field_simp; ring
    rw [e5] at h4; rw [e7]
    change _ ≤ _ - _ - lam / 2 * E + _ at h1
    linarith
  obtain ⟨w', hw⟩ := exists_le_integral iF
  exact ⟨best w', by have := hw.trans total; change ∫ w, (earns P R w (best w) - earns P R w (best w')) ∂ν - lam * ∫ w, off P e w (best w') ∂ν ≤ _ at this; linarith⟩

end One

end OwnForecast
end Bamdp
#print axioms Bamdp.OwnForecast.apart
#print axioms Bamdp.OwnForecast.one_state
