import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# Stopping the later advantages in a suffix lesson

On a fixed tape let the issued advantage prediction be ⟪φᵢ,w⟫. The
feature is centred in the actual command law. Each lesson differentiates
the prediction at i while holding the subtractions at all later turns
fixed. At a fixed point all these predictions use the very same w.

This is an estimating equation. Its linear part is in general asymmetric.
Despite that, it has exactly one solution on the span of the lived rows.
The pathwise results require neither independence nor good coverage.
Statistical use of the estimate additionally needs centring, predictable
features and a premise about approximation of the advantages.
-/

namespace StoppedSuffix
noncomputable section
open Finset
open scoped RealInnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

def running (φ : ℕ → E) (n : ℕ) : E := ∑ i ∈ range n, φ i

omit [InnerProductSpace ℝ E] in
theorem running_succ (φ : ℕ → E) (n : ℕ) :
    running φ (n+1) = running φ n + φ n := sum_range_succ _ _

def operator (φ : ℕ → E) (n : ℕ) : E →ₗ[ℝ] E where
  toFun w := ∑ i ∈ range n, ⟪φ i, w⟫ • running φ (i+1)
  map_add' x y := by simp only [inner_add_right, add_smul, sum_add_distrib]
  map_smul' c x := by simp only [real_inner_smul_right, RingHom.id_apply, smul_sum, smul_smul]

def rhs (φ : ℕ → E) (r b : ℕ → ℝ) (n : ℕ) : E :=
  (∑ i ∈ range n, (r i • running φ (i+1) - b i • φ i)) + b n • running φ n

def energy (φ : ℕ → E) (n : ℕ) (w : E) := ∑ i ∈ range n, ⟪φ i, w⟫^2

theorem coercive (φ : ℕ → E) (n : ℕ) (w : E) :
    2 * ⟪operator φ n w, w⟫ = energy φ n w + ⟪running φ n, w⟫^2 := by
  induction n with
  | zero => simp [operator, energy, running]
  | succ n ih =>
    have step : operator φ (n+1) w =
        operator φ n w + ⟪φ n, w⟫ • running φ (n+1) := sum_range_succ _ _
    have add : energy φ (n+1) w = energy φ n w + ⟪φ n, w⟫^2 := sum_range_succ _ _
    rw [step, add, inner_add_left, real_inner_smul_left, running_succ, inner_add_left]
    linarith

def lived (φ : ℕ → E) (n : ℕ) := Submodule.span ℝ (φ '' Set.Iio n)

lemma row_mem (φ : ℕ → E) (n i : ℕ) (hi : i < n) : φ i ∈ lived φ n :=
  Submodule.subset_span ⟨i, hi, rfl⟩

lemma running_mem (φ : ℕ → E) (n i : ℕ) (hi : i ≤ n) : running φ i ∈ lived φ n :=
  (lived φ n).sum_mem fun j hj => row_mem _ _ j (lt_of_lt_of_le (mem_range.mp hj) hi)

lemma maps (φ : ℕ → E) (n : ℕ) (w : E) : operator φ n w ∈ lived φ n :=
  (lived φ n).sum_mem fun i hi =>
    (lived φ n).smul_mem _ (running_mem φ n (i+1) (mem_range.mp hi))

lemma target_mem (φ : ℕ → E) (n : ℕ) (r b : ℕ → ℝ) : rhs φ r b n ∈ lived φ n := by
  refine (lived φ n).add_mem ((lived φ n).sum_mem fun i hi => ?_)
    ((lived φ n).smul_mem _ (running_mem φ n n le_rfl))
  exact (lived φ n).sub_mem
    ((lived φ n).smul_mem _ (running_mem φ n (i+1) (mem_range.mp hi)))
    ((lived φ n).smul_mem _ (row_mem φ n i (mem_range.mp hi)))

/-- All solutions agree on every contrast in the span, even for
a parameterization with more weights than observations. -/
theorem identified (φ : ℕ → E) (n : ℕ) {w v : E}
    (same : operator φ n w = operator φ n v) (x : E) (hx : x ∈ lived φ n) :
    ⟪x, w-v⟫ = 0 := by
  have h := coercive φ n (w-v)
  rw [map_sub, same, sub_self, inner_zero_left, mul_zero] at h
  have nonneg : 0 ≤ energy φ n (w-v) := sum_nonneg fun _ _ => sq_nonneg _
  have no : energy φ n (w-v) = 0 := by linarith [sq_nonneg ⟪running φ n, w-v⟫]
  have each := (sum_eq_zero_iff_of_nonneg (s := range n)
    (f := fun i => ⟪φ i, w-v⟫^2) (fun _ _ => sq_nonneg _)).mp no
  unfold lived at hx
  induction hx using Submodule.span_induction with
  | mem a ha =>
    obtain ⟨i, hi, rfl⟩ := ha
    exact sq_eq_zero_iff.mp (each i (mem_range.mpr hi))
  | zero => exact inner_zero_left _
  | add _ _ _ _ g h' => rw [inner_add_left, g, h', add_zero]
  | smul _ _ _ g => rw [real_inner_smul_left, g, mul_zero]

theorem solve [FiniteDimensional ℝ E] (φ : ℕ → E) (n : ℕ) (r b : ℕ → ℝ) :
    ∃! w : lived φ n, operator φ n w = rhs φ r b n := by
  let M : lived φ n →ₗ[ℝ] lived φ n :=
    (operator φ n).restrict fun w _ => maps φ n w
  have inj : Function.Injective M := by
    intro w v hw
    have d := identified φ n (w := w) (v := v) (congrArg Subtype.val hw)
      (w.val - v.val) ((lived φ n).sub_mem w.property v.property)
    rw [real_inner_self_eq_norm_sq, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero] at d
    exact Subtype.ext d
  obtain ⟨w, hw⟩ := LinearMap.surjective_of_injective inj ⟨rhs φ r b n, target_mem φ n r b⟩
  exact ⟨w, congrArg Subtype.val hw, fun v hv => inj ((Subtype.ext hv).trans hw.symm)⟩

private theorem reindex (φ : ℕ → E) (x : ℕ → ℝ) (n : ℕ) :
    ∑ i ∈ range n, (∑ j ∈ Ico i n, x j) • φ i =
      ∑ j ∈ range n, x j • running φ (j+1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, sum_range_succ, ← ih, running_succ]
    have a : (∑ i ∈ range n, (∑ j ∈ Ico i (n+1), x j) • φ i) =
        (∑ i ∈ range n, (∑ j ∈ Ico i n, x j) • φ i) + x n • running φ n := by
      rw [running, smul_sum, ← sum_add_distrib]
      apply sum_congr rfl
      intro i hi
      rw [sum_Ico_succ_top (mem_range.mp hi).le, add_smul]
    rw [a, smul_add]
    simp [add_assoc]

/-- This is the sum of the suffix gradients with the later controls
held. Only the fixed point uses the same w on both sides of a label. -/
theorem forwards (φ : ℕ → E) (r b : ℕ → ℝ) (n : ℕ) (w : E) :
    (∑ i ∈ range n, ((∑ j ∈ Ico i n, (r j - ⟪φ j, w⟫)) + b n - b i) • φ i) =
      rhs φ r b n - operator φ n w := by
  simp only [sub_smul, add_smul, sum_sub_distrib, sum_add_distrib]
  rw [reindex, reindex, ← smul_sum]
  simp only [rhs, running, operator, LinearMap.coe_mk, AddHom.coe_mk, sum_sub_distrib]
  abel

/-- One identity for any comparator, including a misspecified one.
The endpoint level is charged once. Omitted effects of an action are
charged on the full prefix of features up to that action. -/
theorem error (φ : ℕ → E) (r b V A : ℕ → ℝ) (n : ℕ) (w v : E)
    (solved : operator φ n w = rhs φ r b n)
    (sure : ∀ t < n, r t = V t - V (t+1) + A t) :
    operator φ n (w-v) =
      (∑ i ∈ range n, (V i - b i) • φ i) - (V n - b n) • running φ n +
      ∑ i ∈ range n, (A i - ⟪φ i, v⟫) • running φ (i+1) := by
  let F := fun i => V i • running φ i
  have row (i : ℕ) (hi : i ∈ range n) :
      r i • running φ (i+1) - b i • φ i - ⟪φ i, v⟫ • running φ (i+1) =
        (V i - b i) • φ i + (A i - ⟪φ i, v⟫) • running φ (i+1) -
        (F (i+1) - F i) := by
    rw [sure i (mem_range.mp hi)]
    unfold F
    rw [running_succ]
    simp only [add_smul, sub_smul, smul_add]
    abel
  have h := sum_congr (s₁ := range n) rfl row
  rw [sum_sub_distrib] at h
  conv_rhs at h => rw [sum_sub_distrib, sum_range_sub F, sum_add_distrib]
  have start : F 0 = 0 := by simp [F, running]
  rw [start, sub_zero] at h
  rw [map_sub, solved, rhs, add_sub_right_comm]
  change (_ - ∑ i ∈ range n, ⟪φ i, v⟫ • running φ (i+1)) + _ = _
  rw [h, sub_smul]
  unfold F
  abel

/-- The curvature lower bound need only hold along this error.
The last level error appears once even when all prefix features agree. -/
theorem stable (φ : ℕ → E) (n : ℕ) (e z : E) (h κ : ℝ)
    (pos : 0 < κ) (frame : κ * ‖e‖^2 ≤ energy φ n e)
    (equation : operator φ n e = z - h • running φ n) :
    energy φ n e + ⟪running φ n, e⟫^2 ≤ 4 * (‖z‖^2 / κ + h^2) := by
  have young : 2 * ⟪z, e⟫ ≤ 2 * (‖z‖^2 / κ) + κ / 2 * ‖e‖^2 := by
    have d := sq_nonneg ‖z - (κ/2) • e‖
    rw [norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos (by positivity),
      real_inner_smul_right] at d
    field_simp
    linarith only [d]
  have id := coercive φ n e
  rw [equation, inner_sub_left, real_inner_smul_left] at id
  linarith only [id, young, frame, sq_nonneg (⟪running φ n, e⟫ + 2*h)]

/-- With a correctly specified advantage, the other error on the
right is a sum of current centred features times *current* level
errors. The last level need not be a correct extrapolation. -/
theorem specified (φ : ℕ → E) (r b V : ℕ → ℝ) (n : ℕ) (w v : E)
    (solved : operator φ n w = rhs φ r b n)
    (sure : ∀ i < n, r i = V i - V (i+1) + ⟪φ i, v⟫)
    (κ : ℝ) (pos : 0 < κ) (frame : κ * ‖w-v‖^2 ≤ energy φ n (w-v)) :
    energy φ n (w-v) ≤ 4 * (‖∑ i ∈ range n, (V i - b i) • φ i‖^2 / κ + (V n - b n)^2) := by
  have eq := error φ r b V (fun i => ⟪φ i, v⟫) n w v solved sure
  simp only [sub_self, zero_smul, sum_const_zero, add_zero] at eq
  exact (le_add_of_nonneg_right (sq_nonneg _)).trans (stable φ n _ _ _ κ pos frame eq)

private lemma orthogonal {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (z : Ω → ℕ → E) (n : ℕ)
    (orth : ∀ i < n, ∑ ω, p ω * ⟪running (z ω) i, z ω i⟫ = 0) :
    ∑ ω, p ω * ‖running (z ω) n‖^2 = ∑ ω, p ω * ∑ i ∈ range n, ‖z ω i‖^2 := by
  induction n with
  | zero => simp [running]
  | succ n ih =>
    have prev := ih fun i hi => orth i (by omega)
    have end_step := orth n (by omega)
    simp only [running_succ, norm_add_sq_real, sum_range_succ, mul_add, sum_add_distrib]
    rw [prev]
    have cross : (∑ ω, p ω * (2 * ⟪running (z ω) n, z ω n⟫)) = 0 := by
      rw [← mul_zero (2:ℝ), ← end_step, mul_sum]
      exact sum_congr rfl fun _ _ => by ring
    rw [cross, add_zero]

/-- Finite population bound for an estimate selected on the very tape
graded here. The orthogonality follows from predictable baseline errors
and features centred over the current command. No independence of
different histories, and no coverage of unseen contrasts, is implied. -/
theorem expected {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (φ : Ω → ℕ → E) (r b V : Ω → ℕ → ℝ) (n : ℕ) (w : Ω → E) (v : E)
    (hp : ∀ ω, 0 ≤ p ω)
    (solved : ∀ ω, operator (φ ω) n (w ω) = rhs (φ ω) (r ω) (b ω) n)
    (sure : ∀ ω i, i < n → r ω i = V ω i - V ω (i+1) + ⟪φ ω i, v⟫)
    (κ : ℝ) (pos : 0 < κ)
    (frame : ∀ ω, κ * ‖w ω-v‖^2 ≤ energy (φ ω) n (w ω-v))
    (orth : ∀ i < n, ∑ ω, p ω *
      ⟪running (fun j => (V ω j - b ω j) • φ ω j) i, (V ω i - b ω i) • φ ω i⟫ = 0) :
    ∑ ω, p ω * energy (φ ω) n (w ω-v) ≤
      4 * ((∑ ω, p ω * ∑ i ∈ range n, ‖(V ω i - b ω i) • φ ω i‖^2) / κ +
        ∑ ω, p ω * (V ω n - b ω n)^2) := by
  have eq := orthogonal p (fun ω i => (V ω i - b ω i) • φ ω i) n orth
  rw [← eq, sum_div, ← sum_add_distrib, mul_sum]
  refine sum_le_sum fun ω _ => ?_
  have h := mul_le_mul_of_nonneg_left
    (specified (φ ω) (r ω) (b ω) (V ω) n (w ω) v (solved ω) (sure ω) κ pos (frame ω)) (hp ω)
  refine h.trans_eq ?_
  unfold running
  ring

/-- Two orthogonalities with opposite implications. Let u be the stopped
solve and v the latent true coefficient. Z is its signed estimating error.

* Centring given the body and the past makes Z orthogonal to v.
* If u is the posterior mean on the lived span, Z is orthogonal to u,
  since the conditional mean of Z given the tape is zero.

Under these two moments, the estimated contrast is already exact in
every direction of positive probability on the tape. The conclusion
does not apply to every solution of an arbitrary Bayesian model. -/
theorem posterior_exact {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (φ : Ω → ℕ → E) (n : ℕ) (u v Z : Ω → E)
    (hp : ∀ ω, 0 ≤ p ω)
    (eq : ∀ ω, operator (φ ω) n (u ω-v ω) = Z ω)
    (prior : ∑ ω, p ω * ⟪Z ω, v ω⟫ = 0)
    (post : ∑ ω, p ω * ⟪Z ω, u ω⟫ = 0) :
    ∀ ω, 0 < p ω → (∀ i < n, ⟪φ ω i, u ω-v ω⟫ = 0) ∧ Z ω = 0 := by
  let Y := fun ω => energy (φ ω) n (u ω-v ω) + ⟪running (φ ω) n, u ω-v ω⟫^2
  have nonneg (ω : Ω) : 0 ≤ energy (φ ω) n (u ω-v ω) :=
    sum_nonneg fun _ _ => sq_nonneg _
  have total : ∑ ω, p ω * Y ω = 0 := by
    calc
      _ = ∑ ω, 2 * (p ω * ⟪Z ω, u ω⟫ - p ω * ⟪Z ω, v ω⟫) := by
        refine sum_congr rfl fun ω _ => ?_
        unfold Y
        rw [← coercive, eq ω, inner_sub_right]
        ring
      _ = 0 := by rw [← mul_sum, sum_sub_distrib, post, prior]; norm_num
  intro ω hω
  have val := (sum_eq_zero_iff_of_nonneg (fun a _ =>
    mul_nonneg (hp a) (add_nonneg (nonneg a)
      (sq_nonneg ⟪running (φ a) n, u a-v a⟫)))).mp total ω (mem_univ ω)
  have vz := (mul_eq_zero.mp val).resolve_left hω.ne'
  have zero : energy (φ ω) n (u ω-v ω) = 0 := by
    linarith [nonneg ω, sq_nonneg ⟪running (φ ω) n, u ω-v ω⟫]
  have scalar (i : ℕ) (hi : i ∈ range n) : ⟪φ ω i, u ω-v ω⟫ = 0 := by
    exact sq_eq_zero_iff.mp ((sum_eq_zero_iff_of_nonneg (s := range n)
        (f := fun j => ⟪φ ω j, u ω-v ω⟫^2) (fun _ _ => sq_nonneg _)).mp zero i hi)
  refine ⟨fun i hi => scalar i (mem_range.mpr hi), ?_⟩
  rw [← eq ω]
  change (∑ i ∈ range n, ⟪φ ω i, u ω-v ω⟫ • running (φ ω) (i+1)) = 0
  apply sum_eq_zero
  intro i hi
  rw [scalar i hi, zero_smul]

/-- The completed, well-specified case. With predictable levels, a
posterior interpretation also forces the weighted level noise itself
to be zero. The three moment conditions are stated explicitly, not
inferred from a small observed residual. -/
theorem posterior_levels {Ω : Type*} [Fintype Ω] (p : Ω → ℝ)
    (φ : Ω → ℕ → E) (r b V : Ω → ℕ → ℝ) (n : ℕ) (u v : Ω → E)
    (hp : ∀ ω, 0 ≤ p ω)
    (solved : ∀ ω, operator (φ ω) n (u ω) = rhs (φ ω) (r ω) (b ω) n)
    (sure : ∀ ω i, i < n → r ω i = V ω i - V ω (i+1) + ⟪φ ω i, v ω⟫)
    (end_level : ∀ ω, V ω n = b ω n)
    (z : Ω → ℕ → E) (innovation : ∀ ω i, z ω i = (V ω i - b ω i) • φ ω i)
    (prior : ∀ i < n, ∑ ω, p ω * ⟪z ω i, v ω⟫ = 0)
    (post : ∑ ω, p ω * ⟪running (z ω) n, u ω⟫ = 0)
    (orth : ∀ i < n, ∑ ω, p ω * ⟪running (z ω) i, z ω i⟫ = 0) :
    (∀ ω, 0 < p ω → ∀ i < n, ⟪φ ω i, u ω-v ω⟫ = 0) ∧
      ∑ ω, p ω * ∑ i ∈ range n, ‖z ω i‖^2 = 0 := by
  have he (ω : Ω) : operator (φ ω) n (u ω-v ω) = running (z ω) n := by
    have e := error (φ ω) (r ω) (b ω) (V ω) (fun i => ⟪φ ω i, v ω⟫)
      n (u ω) (v ω) (solved ω) (sure ω)
    simpa only [running, innovation, end_level, sub_self, zero_smul, sum_const_zero,
      sub_zero, add_zero] using e
  have hv : ∑ ω, p ω * ⟪running (z ω) n, v ω⟫ = 0 := by
    simp only [running, sum_inner, mul_sum]
    rw [sum_comm]
    exact sum_eq_zero fun i hi => prior i (mem_range.mp hi)
  have both := posterior_exact p φ n u v (fun ω => running (z ω) n) hp he hv post
  refine ⟨fun ω hω => (both ω hω).1, ?_⟩
  rw [← orthogonal p z n orth]
  apply sum_eq_zero
  intro ω _
  rcases (hp ω).eq_or_lt with h | h
  · rw [← h, zero_mul]
  · simp [(both ω h).2]

end
end StoppedSuffix

#print axioms StoppedSuffix.coercive
#print axioms StoppedSuffix.identified
#print axioms StoppedSuffix.solve
#print axioms StoppedSuffix.forwards
#print axioms StoppedSuffix.error
#print axioms StoppedSuffix.stable
#print axioms StoppedSuffix.specified
#print axioms StoppedSuffix.expected
#print axioms StoppedSuffix.posterior_exact
#print axioms StoppedSuffix.posterior_levels
