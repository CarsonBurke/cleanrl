import SmallMemoryPay

/-!
One retained pair of versions. Observable interaction, the loss
transmitted to later rows, and what an updated belief exposes.
-/
namespace VersionMerge
open Finset
noncomputable section

/-- f is a centered density ratio and m its conditional expectation
on one set of observations. The missing cost is a square. -/
theorem visible {I : Type*} [Fintype I] (q f : I → ℝ) (m : ℝ)
    (pos : ∀ i, 0 ≤ q i) (cond : ∑ i, q i*f i = (∑ i, q i)*m) :
    (∑ i, q i*f i^2) - (∑ i, q i)*m^2 = ∑ i, q i*(f i-m)^2 ∧
    (∑ i, q i)*m^2 ≤ ∑ i, q i*f i^2 := by
  have he : (∑ i, q i*f i^2) - (∑ i, q i)*m^2 = ∑ i, q i*(f i-m)^2 := by
    have eq : ∀ i, q i*(f i-m)^2 = q i*f i^2 - 2*m*(q i*f i) + q i*m^2 :=
      fun _ => by ring
    simp only [eq, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, cond]
    ring
  refine ⟨he, sub_nonneg.mp ?_⟩
  rw [he]
  exact sum_nonneg fun i _ => mul_nonneg (pos i) (sq_nonneg _)

/-- Coefficients a,b are the probabilities of a given later record
conditional on one latent state, under two version labels. -/
theorem interaction (p a b x y : ℝ) :
    (1-p)*a*x+p*b*y - ((1-p)*a+p*b)*((1-p)*x+p*y) =
    p*(1-p)*(b-a)*(y-x) := by ring

theorem hidden_pair (p post x y : ℝ) :
    let base := (1-p)*x+p*y
    let current := (1-post)*x+post*y
    (current-base)^2 = (post-p)^2*(y-x)^2 := by
  dsimp
  ring

theorem exposed {I : Type*} [Fintype I] (w q : I → ℝ) (p : ℝ)
    (mass : ∑ i, w i = 1) (mean : ∑ i, w i*q i = p) :
    (∑ i, w i*(q i-p)^2) + (∑ i, w i*(q i*(1-q i))) = p*(1-p) := by
  rw [← sum_add_distrib]
  have he : ∀ i, w i*(q i-p)^2 + w i*(q i*(1-q i)) =
      (1-2*p)*(w i*q i)+w i*p^2 := fun i => by ring
  simp only [he, sum_add_distrib, ← mul_sum, ← sum_mul, mean, mass]
  ring

/-- Later response to the old contrast, plus a changed-odds and a
changed-write term. R is a scalar component of a transported vector. -/
theorem transfer (p post other r0 r1 x y a b u v : ℝ)
    (h0 : x-a = -p*r0+u) (h1 : y-b = (1-p)*r1+v) :
    ((1-post)*x+post*y)-((1-other)*a+other*b) =
    (post-p)*((1-p)*r1+p*r0)+p*(1-p)*(r1-r0)+
      (post-other)*(b-a)+(1-post)*u+post*v := by
  rw [show x = a-p*r0+u by linarith, show y = b+(1-p)*r1+v by linarith]
  ring

theorem price (e d odds write : ℝ) (split : e = d+odds+write) :
    e^2 ≤ 3*(d^2+odds^2+write^2) := by
  rw [split]
  nlinarith [sq_nonneg (d-odds), sq_nonneg (odds-write), sq_nonneg (write-d)]

/-- A scalar observation of a fact under common linear gain uses
part of the squared distance. Extra drift only decreases the rest. -/
theorem spend (c r x z : ℝ) (hc : 0 < c) (hr : 0 < r) :
    let s := r+c*x^2
    let k := c*x/s
    let c' := c*r/s
    (x*z)^2/s + ((1-k*x)*z)^2/c' = z^2/c := by
  have hs := add_pos_of_pos_of_nonneg hr (mul_nonneg hc.le (sq_nonneg x))
  dsimp only
  field_simp
  ring

theorem budget (v cost : ℕ → ℝ) (n : ℕ)
    (step : ∀ i < n, cost i + v (i+1) ≤ v i) (last : 0 ≤ v n) :
    (∑ i ∈ range n, cost i) ≤ v 0 := by
  have h (m : ℕ) (hm : m ≤ n) : (∑ i ∈ range m, cost i) + v m ≤ v 0 := by
    induction m with
    | zero => simp
    | succ m ih =>
      rw [sum_range_succ, add_assoc]
      exact (add_le_add le_rfl (step m hm)).trans (ih (Nat.le_of_succ_le hm))
  linarith only [h n le_rfl, last]

theorem count (h truth P Q : ℝ)
    (nonzero : (1-h)*P+h*Q ≠ 0) :
    let M := (1-h)*P+h*Q
    let r := h*Q/M
    (((1-truth)*P+truth*Q)-M)*(r-h) =
      (truth-h)*h*(1-h)*(Q-P)^2/M := by
  dsimp only
  apply (eq_div_iff nonzero).mpr
  rw [mul_assoc, sub_mul (h*Q/_ : ℝ) h, div_mul_cancel₀ _ nonzero]
  ring

/-- For conditional independence of Z and V given a binary label,
the density against the product of their marginals factors after centering. -/
theorem hazard_density (p z v : ℝ) (hp : 0 < p) (hq : p < 1) :
    z*v/p+(1-z)*(1-v)/(1-p)-1 = (z-p)*(v-p)/(p*(1-p)) := by
  have h : 0 < 1-p := by linarith
  field_simp
  ring

/-- The squared density discrepancy is exactly the product of the
two fractions of label variance explained by the two observations. -/
theorem hazard_product {I J : Type*} [Fintype I] [Fintype J]
    (p : ℝ) (b z : I → ℝ) (v q : J → ℝ) :
    (∑ i, ∑ j, b i*v j*(((z i-p)*(q j-p))/(p*(1-p)))^2) =
    (∑ i, b i*(z i-p)^2/(p*(1-p))) * (∑ j, v j*(q j-p)^2/(p*(1-p))) := by
  rw [sum_mul]
  apply sum_congr rfl
  intro i _
  rw [mul_sum]
  apply sum_congr rfl
  intro j _
  simp only [div_eq_mul_inv]
  generalize (p * (1 - p))⁻¹ = t
  ring

end
end VersionMerge
