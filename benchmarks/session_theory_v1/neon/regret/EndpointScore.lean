import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Basic

/-!
# How much of the first command the endpoint still knows

A fixed infinitesimal change u of an initial noisy command X = μ + σ z
gives a score Z = u·z/σ. Let Y be a later state (with memory if needed).
A correction of future noises may give a second score M for changes in
the law of Y. More precisely, for every endpoint test f, suppose that
E[M f(Y) | X] differentiates the conditional expectation in direction u.
Then E[M | X] = 0, and differentiation under the initial Gaussian gives
E[M f(Y)] = E[Z f(Y)]. In particular the two scores are orthogonal.

Below we prove the projection algebra. Its premises are tests against
endpoint functions and orthogonality. Existence of a valid correction
and the differentiation conditions are separate questions. An arbitrary
least-norm shift chosen with knowledge of future noise does not supply
these premises.

For the first section, take real L² of the path law as the inner product
space E. The second section spells out the endpoint interpretation for
finite path spaces. The algebra there holds for arbitrary p. For a
probability interpretation take p nonnegative with unit sum. All weights
refer to derivatives of supplied changes.
-/

namespace EndpointScore
noncomputable section
open Finset
open scoped RealInnerProductSpace

section Energy
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Energy saved when the score is replaced by its conditional mean. -/
theorem drop (z u : E) (test : ⟪z - u, u⟫ = 0) :
    ‖z‖^2 = ‖u‖^2 + ‖z - u‖^2 := by
  rw [inner_sub_left, real_inner_self_eq_norm_sq] at test
  rw [norm_sub_sq_real]
  linarith

/-- The slack in the parallel sum bound is a squared residual. -/
theorem exact_slack (z m u : E) (hz : ⟪z - u, u⟫ = 0)
    (hm : ⟪m - u, u⟫ = 0) (orth : ⟪z,m⟫ = 0) :
    let a := ‖z‖^2
    let b := ‖m‖^2
    ‖(b • z + a • m) - (a+b) • u‖^2 =
      (a+b) * (a*b - (a+b)*‖u‖^2) := by
  rw [inner_sub_left, real_inner_self_eq_norm_sq, sub_eq_zero] at hz hm
  dsimp
  rw [norm_sub_sq_real, norm_add_sq_real]
  simp only [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, inner_add_left,
    real_inner_smul_left, real_inner_smul_right, hz, hm, orth]
  ring

/-- If A and B are the two score energies, endpoint energy is at most
AB/(A+B), half their harmonic mean. The product form includes two zeros. -/
theorem harmonic (z m u : E) (hz : ⟪z - u, u⟫ = 0)
    (hm : ⟪m - u, u⟫ = 0) (orth : ⟪z,m⟫ = 0) :
    (‖z‖^2 + ‖m‖^2) * ‖u‖^2 ≤ ‖z‖^2 * ‖m‖^2 := by
  rcases (show 0 ≤ ‖z‖^2 + ‖m‖^2 by positivity).eq_or_lt with he | hp
  · rw [← he, zero_mul]
    positivity
  apply sub_nonneg.mp
  apply nonneg_of_mul_nonneg_right _ hp
  rw [← exact_slack z m u hz hm orth]
  positivity

/-- Score energy for the Gaussian autoregression. The first act has
variance s2, r is the square of the surviving mean response. Given the
first act, the endpoint has variance s2 * (1-r). -/
theorem autoregression {s2 r : ℝ} (hs : 0 < s2) (hr : r < 1) :
    let a := 1 / s2
    let b := r / (s2 * (1-r))
    (a+b) * (r/s2) = a*b := by
  have h : 1-r ≠ 0 := sub_ne_zero.mpr hr.ne'
  dsimp
  field_simp
  ring

end Energy

section Finite
variable {Ω X Y : Type*} [Fintype Ω]

/-- Orthogonality against every function of the endpoint. -/
def Reads (p : Ω → ℝ) (y : Ω → Y) (z : Ω → ℝ) (u : Y → ℝ) : Prop :=
  ∀ f : Y → ℝ, ∑ i, p i * (z i - u (y i)) * f (y i) = 0

def energy (p z : Ω → ℝ) : ℝ := ∑ i, p i * (z i)^2

/-- A second weight giving the same answer against all endpoint tests
has the same conditional mean. -/
theorem same_read (p z m : Ω → ℝ) (y : Ω → Y) (u : Y → ℝ)
    (hz : Reads p y z u)
    (agree : ∀ f : Y → ℝ, ∑ i, p i * (m i - z i) * f (y i) = 0) :
    Reads p y m u := by
  intro f
  calc
    _ = ∑ i, (p i * (m i - z i) * f (y i) +
              p i * (z i - u (y i)) * f (y i)) := sum_congr rfl fun _ _ => by ring
    _ = 0 := by rw [sum_add_distrib, agree f, hz f, add_zero]

/-- Exact reduction even for a random endpoint payoff f. The two
readings have equal mean, so the reduction in variance is the same. -/
theorem with_pay (p z : Ω → ℝ) (y : Ω → Y) (u f : Y → ℝ)
    (read : Reads p y z u) :
    energy p (fun i => z i * f (y i)) =
      energy p (fun i => u (y i) * f (y i)) +
      energy p (fun i => (z i - u (y i)) * f (y i)) := by
  have ht := read (fun x => 2 * u x * f x ^ 2)
  unfold energy
  calc
    _ = ∑ i, (p i * (u (y i) * f (y i))^2 +
        p i * ((z i - u (y i)) * f (y i))^2 +
        p i * (z i - u (y i)) * (2 * u (y i) * f (y i)^2)) :=
      sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [sum_add_distrib, ht, add_zero, sum_add_distrib]

/-- Given the present state x, knowing the earlier score z does not
change the conditional law of the next state y. -/
def Through (p z : Ω → ℝ) (x : Ω → X) (y : Ω → Y) : Prop :=
  ∀ f : Y → ℝ, ∃ g : X → ℝ, ∀ t : X → ℝ → ℝ,
    ∑ i, p i * t (x i) (z i) * (f (y i) - g (x i)) = 0

/-- The later reading of z can be obtained by averaging the previous
reading conditional on the next state. -/
theorem propagate (p z : Ω → ℝ) (x : Ω → X) (u : X → ℝ) (y : Ω → Y) (v : Y → ℝ)
    (markov : Through p z x y) (now : Reads p x z u) (later : Reads p y z v) :
    Reads p y (u ∘ x) v := by
  apply same_read p z (u ∘ x) y v later
  intro f
  obtain ⟨g, eq⟩ := markov f
  have key := eq (fun a b => b - u a)
  calc
    _ = - ∑ i, (p i * (z i - u (x i)) * (f (y i) - g (x i)) +
        p i * (z i - u (x i)) * g (x i)) := by
      rw [← sum_neg_distrib]
      exact sum_congr rfl fun _ _ => by simp only [Function.comp_apply]; ring
    _ = 0 := by rw [sum_add_distrib, key, now g, add_zero, neg_zero]

/-- Exact dissipation along a held Markov step. -/
theorem carry (p z : Ω → ℝ) (x : Ω → X) (u : X → ℝ) (y : Ω → Y) (v : Y → ℝ)
    (markov : Through p z x y) (now : Reads p x z u) (later : Reads p y z v) :
    energy p (u ∘ x) = energy p (v ∘ y) +
      energy p (fun i => u (x i) - v (y i)) := by
  simpa [Function.comp_def] using with_pay p (u ∘ x) y v (fun _ => 1)
    (propagate p z x u y v markov now later)

/-- A supplied read g of the earlier score can be checked on held-out
rows. Its population score is a lower bound on the information remaining
in the endpoint. A low prediction score need not bound it above. -/
theorem test_gap (p z : Ω → ℝ) (y : Ω → Y) (u g : Y → ℝ)
    (read : Reads p y z u) :
    (∑ i, p i * (2 * z i * g (y i) - g (y i)^2)) =
      energy p (u ∘ y) - energy p (fun i => u (y i) - g (y i)) := by
  have test := read (fun a => 2 * g a)
  unfold energy
  calc
    _ = ∑ i, (p i * (u (y i))^2 - p i * (u (y i) - g (y i))^2 +
        p i * (z i - u (y i)) * (2 * g (y i))) := sum_congr rfl fun _ _ => by ring
    _ = _ := by rw [sum_add_distrib, test, add_zero, sum_sub_distrib]; rfl

end Finite
end
end EndpointScore

#print axioms EndpointScore.drop
#print axioms EndpointScore.exact_slack
#print axioms EndpointScore.harmonic
#print axioms EndpointScore.autoregression
#print axioms EndpointScore.same_read
#print axioms EndpointScore.with_pay
#print axioms EndpointScore.carry
#print axioms EndpointScore.propagate
#print axioms EndpointScore.test_gap
