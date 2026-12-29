import ProgramRows

/-!
# Exact equations and an exact posterior can tell different stories

The prior here is a finite law of deterministic bodies. Conditional on
each public prefix, the likelihood of the command on the record is the
same in every body still possible. We condition on the initial state or
include its likelihood in the prior. The remaining physical likelihood
is an indicator that pay and landing agree with every recorded row.

When all surviving bodies admit the given common linear description,
the posterior mean satisfies all the corresponding equations. The only
uncertainty is in directions outside the equation span. Other features
of the physical record may already have settled those directions.
-/

namespace NoiselessBelief
open scoped RealInnerProductSpace Classical
open Finset NoiselessRead ProgramRows
noncomputable section

structure Law (Ω : Type*) [Fintype Ω] where
  mass : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ mass ω
  total : ∑ ω, mass ω = 1

variable {Ω : Type*} [Fintype Ω] {I : Type*}

namespace Law

variable (p : Law Ω) (ok : Ω → Prop)

def kept (ω : Ω) := if ok ω then p.mass ω else 0

def evidence := ∑ ω, p.kept ok ω

def condition (h : 0 < p.evidence ok) : Law Ω where
  mass ω := p.kept ok ω / p.evidence ok
  nonneg ω := div_nonneg (by unfold kept; split <;> simp [p.nonneg]) h.le
  total := by rw [← sum_div]; exact div_self h.ne'

theorem possible {h : 0 < p.evidence ok} {ω : Ω}
    (hω : 0 < (p.condition ok h).mass ω) : ok ω := by
  by_contra hn
  simp [condition, kept, hn] at hω

/-- c is the likelihood of the commands on this record, including
all adaptive dependence on previous observations. -/
theorem cancel_commands (h : 0 < p.evidence ok) {c : ℝ} (hc : 0 < c) (ω : Ω) :
    (p.kept ok ω * c) / (∑ η, p.kept ok η * c) = (p.condition ok h).mass ω := by
  rw [← sum_mul, mul_div_mul_right _ _ hc.ne']
  rfl

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (θ : Ω → E)

def mean := ∑ ω, p.mass ω • θ ω

def risk (c : E) (b : ℝ) := ∑ ω, p.mass ω * (⟪c, θ ω⟫ - b) ^ 2

def variance (c : E) := ∑ ω, p.mass ω * ⟪c, θ ω - p.mean θ⟫ ^ 2

theorem centred (c : E) :
    ∑ ω, p.mass ω * (⟪c, θ ω⟫ - ⟪c, p.mean θ⟫) = 0 := by
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, p.total, one_mul]
  rw [mean, inner_sum]
  simp [real_inner_smul_right]

theorem bias_variance (c : E) (b : ℝ) :
    p.risk θ c b = (⟪c,p.mean θ⟫ - b) ^ 2 + p.variance θ c := by
  have hc := p.centred θ c
  have he (ω : Ω) : p.mass ω * (⟪c,θ ω⟫ - b) ^ 2 =
      p.mass ω * (⟪c,p.mean θ⟫ - b) ^ 2 + p.mass ω * ⟪c,θ ω - p.mean θ⟫ ^ 2 +
      p.mass ω * (⟪c,θ ω⟫ - ⟪c,p.mean θ⟫) * (2 * (⟪c,p.mean θ⟫ - b)) := by
    rw [inner_sub_right]
    ring
  rw [risk]
  simp_rw [he]
  simp only [sum_add_distrib, ← sum_mul, p.total, hc, one_mul, zero_mul, add_zero, variance]

theorem spread :
    ∑ ω, p.mass ω * ‖θ ω - p.mean θ‖ ^ 2 =
      (∑ ω, p.mass ω * ‖θ ω‖ ^ 2) - ‖p.mean θ‖ ^ 2 := by
  have hm : ∑ ω, p.mass ω * ⟪θ ω,p.mean θ⟫ = ‖p.mean θ‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq]
    conv_rhs => lhs; rw [mean]
    simp [sum_inner, real_inner_smul_left]
  have he (ω : Ω) : p.mass ω * ‖θ ω - p.mean θ‖ ^ 2 =
      p.mass ω * ‖θ ω‖ ^ 2 - 2 * (p.mass ω * ⟪θ ω,p.mean θ⟫) +
      p.mass ω * ‖p.mean θ‖ ^ 2 := by
    rw [norm_sub_sq_real]
    ring
  simp_rw [he]
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, hm, ← sum_mul, p.total]
  ring

theorem var_bound (c : E) :
    p.variance θ c ≤ ‖c‖ ^ 2 * ((∑ ω, p.mass ω * ‖θ ω‖ ^ 2) - ‖p.mean θ‖ ^ 2) := by
  rw [← p.spread θ, variance, mul_sum]
  refine sum_le_sum fun ω _ => ?_
  rw [mul_left_comm (‖c‖ ^ 2)]
  apply mul_le_mul_of_nonneg_left _ (p.nonneg _)
  simpa only [sq_abs, mul_pow] using
    pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm c (θ ω - p.mean θ)) 2

variable {z : I → E} {y : I → ℝ}

theorem mean_fits (h : ∀ ω, 0 < p.mass ω → Fits z y (θ ω)) :
    Fits z y (p.mean θ) := by
  intro i
  have he (ω : Ω) : ⟪z i,p.mass ω • θ ω⟫ = p.mass ω * y i := by
    rcases (p.nonneg ω).eq_or_lt with hz | hp
    · simp [← hz]
    rw [real_inner_smul_right, h ω hp]
  rw [mean, inner_sum]
  simp_rw [he]
  rw [← sum_mul, p.total, one_mul]

variable [FiniteDimensional ℝ E]

theorem remaining (h : ∀ ω, 0 < p.mass ω → Fits z y (θ ω)) (c : E) :
    p.variance θ c = p.variance θ (NoiselessRead.residual (rows z) c) := by
  apply sum_congr rfl
  intro ω _
  rcases (p.nonneg ω).eq_or_lt with hz | hp
  · simp [← hz]
  have he := (fits_iff (p.mean_fits θ h) (θ ω)).mp (h ω hp)
  rw [NoiselessRead.residual, inner_sub_left, (rows z).inner_starProjection_left_eq_right,
    map_sub, he, sub_self, inner_zero_right, sub_zero]

theorem exact_risk (h : ∀ ω, 0 < p.mass ω → Fits z y (θ ω)) (c : E) (b : ℝ) :
    p.risk θ c b = (⟪c,p.mean θ⟫ - b) ^ 2 +
      p.variance θ (NoiselessRead.residual (rows z) c) := by
  rw [p.bias_variance, p.remaining θ h c]

/-- A posterior need not have zero conditional mean in untested
directions. This is the entire price of using the minimum norm
solution in place of the posterior mean under squared error. -/
theorem minimum_norm_cost (h : ∀ ω, 0 < p.mass ω → Fits z y (θ ω))
    {v : E} (hv : Fits z y v) (c : E) :
    let m := p.mean θ
    p.risk θ c ⟪c,(rows z).starProjection v⟫ - p.risk θ c ⟪c,m⟫ =
      ⟪NoiselessRead.residual (rows z) c,m⟫ ^ 2 := by
  intro m
  rw [(fits_iff (p.mean_fits θ h) v).mp hv, p.bias_variance, p.bias_variance,
    NoiselessRead.residual, inner_sub_left,
    (rows z).inner_starProjection_left_eq_right]
  dsimp [m]
  ring

end Law

variable {S A B J E : Type*} [Fintype J]
variable [NormedAddCommGroup E] [InnerProductSpace ℝ E]
variable (prior : Law Ω) (D : Ω → Body S A) (P : Program S A B J)
    (F : Features S A B E) (tape : I → Lesson S A B) (θ : Ω → E)

def agrees (ω : Ω) : Prop := ∀ i, (D ω).Lived (tape i).row

/-- Exact conditioning on the physical record implies agreement on
the equations, without any requirement on how the record was chosen. -/
theorem conditional_fits {T : ℕ} (he : 0 < prior.evidence (agrees D tape))
    (hq : ∀ ω, agrees D tape ω → Represents (D ω) P F T (θ ω))
    (ht : ∀ i, (tape i).left < T) :
    ∀ ω, 0 < (prior.condition (agrees D tape) he).mass ω →
      Fits (design P F tape) (labels tape) (θ ω) := by
  intro ω hω
  have ho := prior.possible _ hω
  exact fits_record (D ω) P F tape (hq ω ho) (fun i => ⟨ho i, ht i⟩)

theorem posterior [FiniteDimensional ℝ E] {T : ℕ}
    (he : 0 < prior.evidence (agrees D tape))
    (hq : ∀ ω, agrees D tape ω → Represents (D ω) P F T (θ ω))
    (ht : ∀ i, (tape i).left < T) (c : E) (b : ℝ) :
    let p := prior.condition (agrees D tape) he
    let u := NoiselessRead.residual (rows (design P F tape)) c
    Fits (design P F tape) (labels tape) (p.mean θ) ∧
    p.risk θ c b = (⟪c,p.mean θ⟫ - b) ^ 2 + p.variance θ u ∧
    p.variance θ u ≤ ‖u‖ ^ 2 * ((∑ ω, p.mass ω * ‖θ ω‖ ^ 2) - ‖p.mean θ‖ ^ 2) := by
  intro p u
  have hf := conditional_fits prior D P F tape θ he hq ht
  exact ⟨p.mean_fits θ hf, p.exact_risk θ hf c b, p.var_bound θ u⟩

namespace Example

def sign (ω : Bool) : ℝ := if ω then 1 else -1

/-- With reveal=false, landing is always true. With reveal=true it
gives away the hidden sign. Pay is the same function in the two cases. -/
def body (reveal ω : Bool) : Body Bool ℝ where
  pay _ a := a * sign ω
  land _ _ := if reveal then ω else true

def fixed : Program Bool ℝ Unit Unit :=
  deterministic (fun _ b _ => b) (fun _ _ _ => 0)

def features : Features Bool ℝ Unit ℝ where
  φ h _ _ a := if h = 0 then 0 else a
  terminal := by simp

def tape0 : Unit → Lesson Bool ℝ Unit :=
  fun _ => ⟨⟨false, 0, 0, true⟩, 0, ()⟩

def coin : Law Bool where
  mass _ := 1/2
  nonneg _ := by norm_num
  total := by norm_num

theorem exact (reveal ω : Bool) (n : ℕ) :
    Represents (body reveal ω) fixed features n (sign ω) := by
  rw [represents_iff]
  intro r hr h _ b
  have he : r.pay = r.act * sign ω := (congrArg Row.pay hr).symm
  rw [he]
  simp [test, fixed, features, later, deterministic, inner, mul_comm]

theorem blank_test (i : Unit) :
    design fixed features tape0 i = 0 ∧ labels tape0 i = 0 := by
  simp [design, test, tape0, features, fixed, deterministic, later, labels]

theorem live (reveal ω : Bool) :
    agrees (body reveal) tape0 ω ↔ (reveal = false ∨ ω = true) := by
  cases reveal <;> cases ω <;> simp [agrees, tape0, Body.Lived, Body.row, body]

theorem positive (reveal : Bool) : 0 < coin.evidence (agrees (body reveal) tape0) := by
  cases reveal <;> norm_num [Law.evidence, Law.kept, live, coin]

def after (reveal : Bool) := coin.condition (agrees (body reveal) tape0) (positive reveal)

/-- On the same observed row and with the same exact linear equation,
the true posterior risk of the read c=1 can be zero or one. An answer
of zero, the minimum norm solution, costs one under either law. -/
theorem separation (reveal : Bool) :
    let p := after reveal
    p.risk sign 1 ⟪(1:ℝ),p.mean sign⟫ = (if reveal then 0 else 1) ∧
    p.risk sign 1 0 = 1 := by
  cases reveal <;> norm_num [after, Law.condition, Law.kept, Law.evidence, Law.risk, Law.mean,
    coin, live, sign, inner]
end Example

end
end NoiselessBelief

#print axioms NoiselessBelief.Law.cancel_commands
#print axioms NoiselessBelief.Law.bias_variance
#print axioms NoiselessBelief.Law.var_bound
#print axioms NoiselessBelief.Law.mean_fits
#print axioms NoiselessBelief.Law.minimum_norm_cost
#print axioms NoiselessBelief.posterior
#print axioms NoiselessBelief.Example.exact
#print axioms NoiselessBelief.Example.blank_test
#print axioms NoiselessBelief.Example.separation
