import Mathlib.Tactic

/-!
# A read can move the alternatives together or apart

In units of τ = 1, an unknown pair of independent fair signs X and Y is drawn
once. Every command pays deterministically in that world, however often used.
Reading pays X − 1. The alternatives pay X + Y and either Y − X or X − Y.
The centered Gram matrices differ by conjugation by diag(1,1,−1), so any
quantity invariant under this change of signs agrees. The value of reading
depends on the **signed contrast** of posterior means. We evaluate one
specified read followed by holding the greedy command, without optimizing
over strategies or choosing a length.
-/

namespace ContrastSymmetry

noncomputable section

private lemma twice_max (a b : ℝ) : max a b + max a b = a + b + |a - b| := by
  rcases le_total a b with h | h
  · rw [max_eq_right h, abs_of_nonpos (sub_nonpos.mpr h)]
    ring
  · rw [max_eq_left h, abs_of_nonneg (sub_nonneg.mpr h)]
    ring

/-- At any fixed current state, take E to be conditional expectation over
the next observation. Only linearity and the two martingale identities enter. -/
theorem two_alternative_gain {Ω : Type*} (E : (Ω → ℝ) →ₗ[ℝ] ℝ) (u v : Ω → ℝ)
    {a b : ℝ} (hu : E u = a) (hv : E v = b) :
    E (fun o => max (u o) (v o)) - max a b =
      (E (fun o => |u o - v o|) - |a - b|) / 2 := by
  have h : (fun o => max (u o) (v o)) + (fun o => max (u o) (v o)) =
      u + v + (fun o => |u o - v o|) := funext fun o => twice_max _ _
  have he := congrArg E h
  rw [map_add, map_add, map_add, hu, hv] at he
  linarith [twice_max a b]

/-- Iterating `fair` over x and y gives the independent uniform product law. -/
def fair : (Bool → ℝ) →ₗ[ℝ] ℝ where
  toFun f := (f false + f true) / 2
  map_add' f g := by simp only [Pi.add_apply]; ring
  map_smul' c f := by simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]; ring

lemma fair_apply (f : Bool → ℝ) : fair f = (f false + f true) / 2 := rfl

def sign (x : Bool) : ℝ := if x then 1 else -1

inductive Model | opposed | common
inductive Command | read | A | B

def pay (m : Model) (i : Command) (x y : Bool) : ℝ :=
  match i with
  | .read => sign x - 1
  | .A => sign x + sign y
  | .B => match m with
    | .opposed => sign y - sign x
    | .common => sign x - sign y

theorem read_reveals (m : Model) (x y x' y' : Bool) :
    pay m .read x y = pay m .read x' y' ↔ x = x' := by
  cases x <;> cases x' <;> norm_num [pay, sign]

/-- After observing the read, X is known and Y remains fair. -/
def post (m : Model) (x : Bool) (i : Command) := fair fun y => pay m i x y

def prior (m : Model) (i : Command) := fair fun x => post m x i

theorem posterior_means (x : Bool) :
    post .opposed x .A = sign x ∧ post .opposed x .B = -sign x ∧
    post .common x .A = sign x ∧ post .common x .B = sign x := by
  cases x <;> norm_num [post, fair_apply, pay, sign]

theorem prior_means (m : Model) :
    prior m .read = -1 ∧ prior m .A = 0 ∧ prior m .B = 0 := by
  cases m <;> norm_num [prior, post, fair_apply, pay, sign]

def centered (m : Model) (i : Command) (x y : Bool) := pay m i x y - prior m i

def gram (m : Model) (i j : Command) :=
  fair fun x => fair fun y => centered m i x y * centered m j x y

def flip : Command → ℝ
  | .read | .A => 1
  | .B => -1

theorem centered_flip (i : Command) (x y : Bool) :
    centered .common i x y = flip i * centered .opposed i x y := by
  cases i <;> norm_num [centered, prior, post, fair_apply, pay, sign, flip]

/-- Pointwise diagonal sign conjugacy, in the order read, A, B. -/
theorem gram_conjugate (i j : Command) :
    gram .common i j = flip i * gram .opposed i j * flip j := by
  simp only [gram, fair_apply, centered_flip]
  ring

private lemma flip_sq (i : Command) : flip i ^ 2 = 1 := by cases i <;> norm_num [flip]

theorem same_variance (i : Command) : gram .common i i = gram .opposed i i := by
  rw [gram_conjugate, mul_right_comm, ← sq, flip_sq, one_mul]

theorem same_squared_covariance (i j : Command) :
    gram .common i j ^ 2 = gram .opposed i j ^ 2 := by
  rw [gram_conjugate, mul_pow, mul_pow, flip_sq, flip_sq, one_mul, mul_one]

theorem prior_variances (m : Model) :
    gram m .read .read = 1 ∧ gram m .A .A = 2 ∧ gram m .B .B = 2 := by
  cases m <;> norm_num [gram, centered, prior, post, fair_apply, pay, sign]

def residual (m : Model) (x : Bool) (i : Command) :=
  fair fun y => (pay m i x y - post m x i) ^ 2

theorem residual_variances (m : Model) (x : Bool) :
    residual m x .read = 0 ∧ residual m x .A = 1 ∧ residual m x .B = 1 := by
  cases m <;> cases x <;> norm_num [residual, post, fair_apply, pay, sign]

/-- Squared revision of the difference of the two means, averaged over the read. -/
def contrastVariance (m : Model) :=
  fair fun x => ((post m x .A - post m x .B) - (prior m .A - prior m .B)) ^ 2

theorem contrast_variances : contrastVariance .opposed = 4 ∧ contrastVariance .common = 0 := by
  norm_num [contrastVariance, prior, post, fair_apply, pay, sign]

def greedy (f : Command → ℝ) := max (f .read) (max (f .A) (f .B))

def c (m : Model) := greedy (prior m)
def a (m : Model) := prior m .read - c m
def d (m : Model) := fair (fun x => greedy (post m x)) - c m

theorem before (m : Model) : c m = 0 ∧ a m = -1 := by
  obtain ⟨hr, hA, hB⟩ := prior_means m
  norm_num [a, c, greedy, hr, hA, hB]

theorem gain_from_contrast (m : Model) :
    d m = (fair (fun x => |post m x .A - post m x .B|) - |prior m .A - prior m .B|) / 2 := by
  have h (x : Bool) : greedy (post m x) = max (post m x .A) (post m x .B) := by
    cases m <;> cases x <;> norm_num [greedy, post, fair_apply, pay, sign]
  have hc : c m = max (prior m .A) (prior m .B) := by
    rw [(before m).1, (prior_means m).2.1, (prior_means m).2.2, max_self]
  simp_rw [d, h, hc]
  exact two_alternative_gain fair (fun x => post m x .A) (fun x => post m x .B) rfl rfl

theorem gains : d .opposed = 1 ∧ d .common = 0 := by
  rw [gain_from_contrast, gain_from_contrast]
  norm_num [prior, post, fair_apply, pay, sign]

/-- Even with prior means and every conditional residual variance, the
entrywise squared Gram matrix does not determine the gain. -/
theorem no_unsigned_estimator :
    ¬ ∃ F : (Command → ℝ) → (Command → Command → ℝ) → (Bool → Command → ℝ) → ℝ,
      ∀ m, F (prior m) (fun i j => gram m i j ^ 2) (residual m) = d m := by
  rintro ⟨F, h⟩
  have hp : prior .common = prior .opposed := by
    funext i
    cases i <;> norm_num [prior, post, fair_apply, pay, sign]
  have hr : residual .common = residual .opposed := by
    funext x i
    cases i <;> cases x <;> norm_num [residual, post, fair_apply, pay, sign]
  have hc := h .common
  simp_rw [hp, hr, same_squared_covariance] at hc
  rw [h, gains.1, gains.2] at hc
  exact one_ne_zero hc

/-- Holds one of the alternatives, ignoring any further observations. -/
def hold (m : Model) (x : Bool) : Command :=
  if post m x .A < post m x .B then .B else .A

theorem hold_greedy (m : Model) (x : Bool) : post m x (hold m x) = greedy (post m x) := by
  cases m <;> cases x <;> norm_num [hold, greedy, post, fair_apply, pay, sign]

/-- Expected actual payoff less L times the prior greedy rate. Each repeat
uses the same world as the read. -/
def value (m : Model) (L : ℕ) :=
  fair (fun x => fair fun y => pay m .read x y + ((L - 1 : ℕ) : ℝ) * pay m (hold m x) x y) -
    L * c m

theorem value_line (m : Model) (L : ℕ) (hL : 1 ≤ L) :
    value m L = a m + ((L : ℝ) - 1) * d m := by
  have h (x : Bool) :
      fair (fun y => pay m .read x y + ((L - 1 : ℕ) : ℝ) * pay m (hold m x) x y) =
        post m x .read + ((L - 1 : ℕ) : ℝ) * greedy (post m x) := by
    rw [← hold_greedy]
    simp only [post, fair_apply]
    ring
  simp_rw [value, h, Nat.cast_sub hL, Nat.cast_one, a, d, prior, fair_apply]
  ring

theorem read_then_hold (L : ℕ) (hL : 1 ≤ L) :
    value .opposed L = (L : ℝ) - 2 ∧ value .common L = -1 := by
  rw [value_line _ _ hL, value_line _ _ hL, (before _).2, (before _).2, gains.1, gains.2]
  constructor <;> ring

end

#print axioms two_alternative_gain
#print axioms gram_conjugate
#print axioms same_variance
#print axioms same_squared_covariance
#print axioms prior_variances
#print axioms residual_variances
#print axioms contrast_variances
#print axioms gains
#print axioms no_unsigned_estimator
#print axioms read_then_hold

end ContrastSymmetry
