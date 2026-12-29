import TapeLimits

/-!
# Noise of overlapping suffixes on a fixed design

Take independent signs xᵢ and ξᵢ, the observed command components at ordered
rows i. The centred suffix label after multiplying by its own xᵢ has error

    xᵢ (∑_{j>i} aᵢⱼ xⱼ + ∑_j bᵢⱼ ξⱼ).

For a held later subtraction aᵢⱼ is the remaining effect of row j, and bᵢⱼ
is the missed effect. Set both to zero outside the rest of the episode.
The ξᵢ coefficient includes today's missed effect. The theorem even allows
other ξ coefficients. Only the x part needs strict temporal order.

The design and read-out coefficients must be fixed independently of these
signs. One cannot condition on a future design chosen by earlier signs.
-/

namespace SuffixOverlap
noncomputable section
open Finset TapeLimits

private theorem sum_squares {I Ω : Type} [Fintype I] [Fintype Ω]
    (z : I → Ω → ℝ) (c : I → ℝ)
    (off : ∀ i j, i ≠ j → ∑ h, z i h * z j h = 0) :
    ∑ h, (∑ i, c i * z i h)^2 = ∑ i, c i ^ 2 * ∑ h, (z i h)^2 := by
  classical
  calc
    _ = ∑ h, ∑ i, ∑ j, c i * c j * (z i h * z j h) := by
      refine sum_congr rfl fun h _ => ?_
      rw [pow_two, sum_mul_sum]
      exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring
    _ = _ := by
      rw [sum_comm]
      refine sum_congr rfl fun i _ => ?_
      rw [sum_comm, sum_eq_single i]
      · rw [← mul_sum, pow_two]
        exact congrArg _ (sum_congr rfl fun h _ => by ring)
      · intro j _ hji
        rw [← mul_sum, off i j hji.symm, mul_zero]
      · simp

section Signs

variable {J : Type} [Fintype J] [DecidableEq J]

private theorem cancels (i : J) (f : (J → Bool) → ℝ)
    (h : ∀ v, f (flip i v) = -f v) : ∑ v, f v = 0 := by
  have a := Equiv.sum_comp (flip i) f
  simp_rw [h, sum_neg_distrib] at a
  linarith

omit [Fintype J] in
private theorem unchanged (u : J → Bool) {i j : J} (h : j ≠ i) :
    sign (flip i u j) = sign (u j) := by
  change sign (if j = i then !(u j) else u j) = _
  simp [h]

private theorem lin_sign (v : J → ℝ) :
    ∑ h : J → Bool, (∑ i, v i * sign (h i))^2 =
      (Fintype.card (J → Bool) : ℝ) * ∑ i, (v i)^2 := by
  have off (i j : J) (hij : i ≠ j) :
      ∑ h : J → Bool, sign (h i) * sign (h j) = 0 := by
    apply cancels i
    intro h

    rw [flip_sign, unchanged h hij.symm, neg_mul]
  have u := sum_squares (fun i (h : J → Bool) => sign (h i)) v off
  have sg (x : Bool) : sign x ^ 2 = 1 := by cases x <;> norm_num [sign]
  simp only [sg, sum_const, card_univ, nsmul_eq_mul, mul_one] at u
  rw [u, ← sum_mul, mul_comm]

end Signs

variable {I : Type} [Fintype I] [LinearOrder I]

def eps (v : I → I ⊕ I → ℝ) (i : I) (h : I ⊕ I → Bool) : ℝ :=
  sign (h (.inl i)) * ∑ j, v i j * sign (h j)

def causal (v : I → I ⊕ I → ℝ) : Prop :=
  ∀ j i, i ≤ j → v j (.inl i) = 0

variable {v : I → I ⊕ I → ℝ}

private theorem sum_unchanged (hv : causal v) {i j : I} (hij : i ≤ j)
    (h : I ⊕ I → Bool) :
    ∑ k, v j k * sign (flip (.inl i) h k) = ∑ k, v j k * sign (h k) := by
  refine sum_congr rfl fun k _ => ?_
  by_cases he : k = .inl i
  · subst k
    rw [hv j i hij, zero_mul, zero_mul]
  · rw [unchanged h he]

theorem centred (hv : causal v) (i : I) : ∑ h, eps v i h = 0 := by
  apply cancels (.inl i)
  intro h
  unfold eps
  rw [flip_sign, sum_unchanged hv le_rfl, neg_mul]

private theorem earlier (hv : causal v) {i j : I} (hij : i < j) :
    ∑ h, eps v i h * eps v j h = 0 := by
  apply cancels (.inl i)
  intro h

  unfold eps
  have hne : (Sum.inl j : I ⊕ I) ≠ .inl i := fun h => hij.ne' (Sum.inl.inj h)
  rw [flip_sign, sum_unchanged hv le_rfl, unchanged h hne, sum_unchanged hv hij.le]
  ring

theorem uncorrelated (hv : causal v) {i j : I} (hij : i ≠ j) :
    ∑ h, eps v i h * eps v j h = 0 := by
  rcases lt_or_gt_of_ne hij with h | h
  · exact earlier hv h
  · simp_rw [mul_comm (eps v i _)]
    exact earlier hv h

/-- This is an expectation over all sign tapes. No asymptotic approximation
or replacement of the empirical normal matrix by its mean is used. -/
theorem variance (hv : causal v) (c : I → ℝ) :
    (∑ h, (∑ i, c i * eps v i h)^2) / (Fintype.card (I ⊕ I → Bool) : ℝ) =
      ∑ i, c i ^ 2 * ∑ j, (v i j)^2 := by
  have hi (i : I) :
      ∑ h, (eps v i h)^2 =
        (Fintype.card (I ⊕ I → Bool) : ℝ) * ∑ j, (v i j)^2 := by
    have sg (x : Bool) : sign x ^ 2 = 1 := by cases x <;> norm_num [sign]
    simp only [eps, mul_pow, sg, one_mul]
    exact lin_sign (v i)
  rw [sum_squares (eps v) c (fun _ _ h => uncorrelated hv h)]
  simp_rw [hi]
  have hcard : (Fintype.card (I ⊕ I → Bool) : ℝ) ≠ 0 := by positivity
  rw [div_eq_iff hcard, sum_mul]
  exact sum_congr rfl fun i _ => by ring

omit [LinearOrder I] in
/-- A sharp comparison with inverse-variance weighting. The h's can be
the number of turns remaining on each row. -/
theorem reciprocal (c h : I → ℝ) (hc : ∑ i, c i = 1)
    (hh : ∀ i, 0 < h i) :
    let H := ∑ i, (h i)⁻¹
    ∑ i, c i ^ 2 * h i = H⁻¹ + ∑ i, (c i - (h i)⁻¹ * H⁻¹)^2 * h i := by
  let H := ∑ i, (h i)⁻¹
  have nz : Nonempty I := by
    by_contra! hn
    simp at hc
  have hH : 0 < H := sum_pos (fun i _ => inv_pos.mpr (hh i)) univ_nonempty
  have step (i : I) :
      (c i - (h i)⁻¹ * H⁻¹)^2 * h i =
      c i ^ 2 * h i - 2 * H⁻¹ * c i + H⁻¹ * H⁻¹ * (h i)⁻¹ := by
    have hni := (hh i).ne'
    field_simp
    ring
  change _ = H⁻¹ + ∑ i, (c i - (h i)⁻¹ * H⁻¹)^2 * h i
  simp_rw [step]
  rw [sum_add_distrib, sum_sub_distrib, ← mul_sum, hc, ← mul_sum]
  change _ = H⁻¹ + (_ - 2 * H⁻¹ * 1 + H⁻¹ * H⁻¹ * H)
  rw [mul_assoc H⁻¹ H⁻¹ H, inv_mul_cancel₀ hH.ne']
  ring

/-- If row i still hears hᵢ independent missed effects of size τ, even
the best fixed linear unbiased average has noise at least τ²/∑(1/hᵢ).
For n complete episodes of k turns the denominator is n times the
k-th harmonic sum. This is a restriction on the labels, not on the tape. -/
theorem harmonic (hv : causal v) (c h : I → ℝ) (τ : ℝ)
    (hc : ∑ i, c i = 1) (hh : ∀ i, 0 < h i)
    (missed : ∀ i, τ^2 * h i ≤ ∑ j, (v i j)^2) :
    τ^2 / (∑ i, (h i)⁻¹) ≤
      (∑ z, (∑ i, c i * eps v i z)^2) / (Fintype.card (I ⊕ I → Bool) : ℝ) := by
  rw [variance hv c, div_eq_mul_inv]
  have base : (∑ i, (h i)⁻¹)⁻¹ ≤ ∑ i, c i ^ 2 * h i := by
    rw [reciprocal c h hc hh]
    exact le_add_of_nonneg_right
      (sum_nonneg fun i _ => mul_nonneg (sq_nonneg _) (hh i).le)
  refine (mul_le_mul_of_nonneg_left base (sq_nonneg τ)).trans ?_
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [mul_left_comm]
  exact mul_le_mul_of_nonneg_left (missed i) (sq_nonneg _)

section KnownSigns

/-- The independence of the weights from the signs is essential. Let S be
the remaining sum of raw residuals and let x 0 be a zero sentinel. Then
x (i+1) * S i is the suffix reading minus the held scalar prediction.
The sign-dependent weights on the left recover each one-turn reading. -/
theorem difference (x S : ℕ → ℝ) (n : ℕ) (start : x 0 = 0) (terminal : S n = 0)
    (hs : ∀ i < n, x (i+1)^2 = 1) :
    ∑ i ∈ range n, (1 - x i * x (i+1)) * (x (i+1) * S i) =
      ∑ i ∈ range n, x (i+1) * (S i - S (i+1)) := by
  let f := fun i => x i * S i
  have step (i : ℕ) (hi : i ∈ range n) :
      (1 - x i * x (i+1)) * (x (i+1) * S i) =
        x (i+1) * (S i - S (i+1)) + (f (i+1) - f i) := by
    unfold f
    linear_combination -x i * S i * hs i (mem_range.mp hi)
  have h := sum_congr rfl step
  rw [sum_add_distrib, sum_range_sub] at h
  simpa [f, start, terminal] using h

/-- Even a normalised average can cancel a common suffix. The signs on
the three rows are x, x, -x. The effect a is what remains after subtracting
the held prediction. The two endpoint readings average just the first two
one-step errors over that prediction, for every value of the later sum. -/
theorem triple (x a u v w tail : ℝ) (hx : x^2 = 1) :
    (x * ((x*a + u) + (x*a + v) + (-x*a + w) + tail) +
      (-x) * ((-x*a + w) + tail)) / 2 = a + x * (u+v) / 2 := by
  linear_combination a * hx

end KnownSigns

end
end SuffixOverlap

#print axioms SuffixOverlap.centred
#print axioms SuffixOverlap.uncorrelated
#print axioms SuffixOverlap.variance
#print axioms SuffixOverlap.reciprocal
#print axioms SuffixOverlap.harmonic
#print axioms SuffixOverlap.difference
#print axioms SuffixOverlap.triple
