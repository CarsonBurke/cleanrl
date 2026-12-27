import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.Convex.Mul
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Tactic

/-!
# Act spread equal to the doubt in the weights

`B x` is the root bend times the slope of the `d` acts times the root doubt over `p` weights at place `x`,
so `(B x)ᵀ * B x` is the turn's price of doubt there. Their mean is `R * R`, with `R = C * Cᵀ`.
`price_falls`: the rate at which a turn's price `l` falls (times the reading noise) is at least `l ^ 3 / (p d)`,
for any bends and any sharing of weights between places.
`price_decay`: a price that falls so stays under `s √(p d / (2 t))`, in the form `2 t l² ≤ p d s²`.
-/

open Matrix Finset
namespace BamdpFreshDraw

variable {m n ι : Type*} [Fintype m] [Fintype n] [Fintype ι]

lemma trace_cauchy (A B : Matrix m n ℝ) :
    (trace (Aᵀ * B)) ^ 2 ≤ trace (Aᵀ * A) * trace (Bᵀ * B) := by
  have h := Finset.sum_mul_sq_le_sq_mul_sq (univ : Finset (n × m)) (fun q => A q.2 q.1) (fun q => B q.2 q.1)
  simpa [trace, Matrix.mul_apply, Fintype.sum_prod_type, pow_two] using h

lemma trace_sq_le_card (S : Matrix m m ℝ) [DecidableEq m] (hS : Sᵀ = S) :
    (trace S) ^ 2 ≤ Fintype.card m * trace (S * S) := by
  have h := trace_cauchy (1 : Matrix m m ℝ) S
  simpa [hS, trace_one] using h

/-- Mixing the order of two symmetric factors can only lower the trace. -/
lemma trace_comm_le (R M : Matrix n n ℝ) (hR : Rᵀ = R) (hM : Mᵀ = M) :
    trace (R * M * (R * M)) ≤ trace (R * R * (M * M)) := by
  have h : 0 ≤ trace ((R * M - M * R)ᵀ * (R * M - M * R)) := by
    simp only [trace, Matrix.diag, Matrix.mul_apply, transpose_apply]
    exact sum_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _
  have e : (R * M - M * R)ᵀ = M * R - R * M := by simp [transpose_sub, transpose_mul, hR, hM]
  rw [e, sub_mul, mul_sub, mul_sub] at h
  simp only [trace_sub] at h
  have h1 : trace (M * R * (R * M)) = trace (R * R * (M * M)) := by
    rw [show M * R * (R * M) = M * (R * R * M) by simp only [Matrix.mul_assoc], trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have h2 : trace (R * M * (M * R)) = trace (R * R * (M * M)) := by
    rw [show R * M * (M * R) = (R * (M * M)) * R by simp only [Matrix.mul_assoc], trace_mul_comm]
    simp only [Matrix.mul_assoc]
  have h3 : trace (M * R * (M * R)) = trace (R * M * (R * M)) := by
    rw [show M * R * (M * R) = M * (R * (M * R)) by simp only [Matrix.mul_assoc], trace_mul_comm]
    simp only [Matrix.mul_assoc]
  linarith

/-- One place: `d` acts read the weighted price with at most a factor `d` lost. -/
lemma one_place [DecidableEq m] (B : Matrix m n ℝ) (R : Matrix n n ℝ) (hR : Rᵀ = R) :
    (trace (R * (Bᵀ * B))) ^ 2 ≤ Fintype.card m * trace (R * R * (Bᵀ * B * (Bᵀ * B))) := by
  have hs : (B * R * Bᵀ)ᵀ = B * R * Bᵀ := by simp [transpose_mul, hR, Matrix.mul_assoc]
  have h := trace_sq_le_card (B * R * Bᵀ) hs
  have e1 : trace (B * R * Bᵀ) = trace (R * (Bᵀ * B)) := by
    rw [Matrix.mul_assoc, trace_mul_comm, Matrix.mul_assoc]
  have e2 : trace (B * R * Bᵀ * (B * R * Bᵀ)) = trace (R * (Bᵀ * B) * (R * (Bᵀ * B))) := by
    rw [show B * R * Bᵀ * (B * R * Bᵀ) = B * (R * (Bᵀ * B) * (R * Bᵀ)) by simp only [Matrix.mul_assoc],
      trace_mul_comm]
    simp only [Matrix.mul_assoc]
  rw [e1, e2] at h
  have hM : (Bᵀ * B)ᵀ = Bᵀ * B := by simp
  exact h.trans (mul_le_mul_of_nonneg_left (trace_comm_le R _ hR hM) (Nat.cast_nonneg _))

/-- `(tr R²)³ ≤ p (tr R³)²` for `R = C Cᵀ`. -/
lemma power_mean [DecidableEq n] (C : Matrix n n ℝ) :
    (trace (C * Cᵀ * (C * Cᵀ))) ^ 3 ≤
      Fintype.card n * (trace (C * Cᵀ * (C * Cᵀ * (C * Cᵀ)))) ^ 2 := by
  set R := C * Cᵀ with hRdef
  have hR : Rᵀ = R := by simp [hRdef]
  have h1 := trace_cauchy C (R * C)
  have e1 : trace (Cᵀ * (R * C)) = trace (R * R) := by
    rw [trace_mul_comm, Matrix.mul_assoc]
  have e2 : trace (Cᵀ * C) = trace R := by rw [trace_mul_comm]
  have e3 : trace ((R * C)ᵀ * (R * C)) = trace (R * (R * R)) := by
    rw [transpose_mul, hR, trace_mul_comm,
      show R * C * (Cᵀ * R) = R * (R * R) by rw [hRdef]; simp only [Matrix.mul_assoc]]
  rw [e1, e2, e3] at h1
  have h2 := trace_sq_le_card R hR
  have h0 : 0 ≤ trace (R * R) := by
    have : trace (R * R) = trace (Rᵀ * R) := by rw [hR]
    rw [this]
    simp only [trace, Matrix.diag, Matrix.mul_apply, transpose_apply]
    exact sum_nonneg fun i _ => sum_nonneg fun j _ => mul_self_nonneg _
  rcases h0.eq_or_lt with hz | hp
  · rw [← hz, zero_pow three_ne_zero]; exact mul_nonneg (Nat.cast_nonneg _) (sq_nonneg _)
  · have h3 : (trace (R * R)) ^ 4 ≤ (trace R) ^ 2 * (trace (R * (R * R))) ^ 2 := by
      have := pow_le_pow_left₀ (sq_nonneg _) h1 2
      nlinarith [this]
    have h4 := h3.trans (mul_le_mul_of_nonneg_right h2 (sq_nonneg (trace (R * (R * R)))))
    have h5 : trace (R * R) * (trace (R * R)) ^ 3 ≤
        trace (R * R) * (Fintype.card n * (trace (R * (R * R))) ^ 2) := by nlinarith [h4]
    exact le_of_mul_le_mul_left h5 hp

/-- With spread equal to the doubt in the acts, the price of a turn falls at least as `l³ / (p d)`. -/
theorem price_falls [DecidableEq m] [DecidableEq n] (π : ι → ℝ) (hπ : ∀ x, 0 ≤ π x)
    (h1 : ∑ x, π x = 1) (B : ι → Matrix m n ℝ) (C : Matrix n n ℝ)
    (hmean : ∑ x, π x • ((B x)ᵀ * B x) = C * Cᵀ * (C * Cᵀ)) :
    (trace (C * Cᵀ * (C * Cᵀ))) ^ 3 ≤ Fintype.card n * Fintype.card m *
      ∑ x, π x * trace (C * Cᵀ * (C * Cᵀ) * ((B x)ᵀ * B x * ((B x)ᵀ * B x))) := by
  set R := C * Cᵀ with hRdef
  have hR : Rᵀ = R := by simp [hRdef]
  have e : trace (R * (R * R)) = ∑ x, π x * trace (R * ((B x)ᵀ * B x)) := by
    rw [← hmean, Matrix.mul_sum, trace_sum]
    exact sum_congr rfl fun x _ => by rw [Matrix.mul_smul, trace_smul, smul_eq_mul]
  have hj : (∑ x, π x * trace (R * ((B x)ᵀ * B x))) ^ 2 ≤
      ∑ x, π x * (trace (R * ((B x)ᵀ * B x))) ^ 2 := by
    have := (even_two.convexOn_pow (𝕜 := ℝ)).map_sum_le (t := univ) (w := π)
      (p := fun x => trace (R * ((B x)ᵀ * B x))) (fun x _ => hπ x) h1 (fun _ _ => Set.mem_univ _)
    simpa [smul_eq_mul] using this
  have ho : ∑ x, π x * (trace (R * ((B x)ᵀ * B x))) ^ 2 ≤
      ∑ x, π x * (Fintype.card m * trace (R * R * ((B x)ᵀ * B x * ((B x)ᵀ * B x)))) :=
    sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (one_place (B x) R hR) (hπ x)
  have hp := power_mean C
  rw [← hRdef, e] at hp
  calc _ ≤ _ := hp
    _ ≤ Fintype.card n * ∑ x, π x * (Fintype.card m *
        trace (R * R * ((B x)ᵀ * B x * ((B x)ᵀ * B x)))) :=
      mul_le_mul_of_nonneg_left (hj.trans ho) (Nat.cast_nonneg _)
    _ = _ := by
      rw [mul_assoc (Fintype.card n : ℝ), Finset.mul_sum _ _ (Fintype.card m : ℝ)]
      refine congrArg _ (sum_congr rfl fun x _ => ?_)
      ring

/-- A positive price falling at least as `l³ / (p d s²)` obeys `2 t l² ≤ p d s²`. -/
theorem price_decay (l l' : ℝ → ℝ) (k : ℝ) (hk : 0 < k) (hpos : ∀ t, 0 ≤ t → 0 < l t)
    (hd : ∀ t, 0 ≤ t → HasDerivAt l (l' t) t) (hl : ∀ t, 0 ≤ t → l' t ≤ -(l t) ^ 3 / k)
    {t : ℝ} (ht : 0 ≤ t) : 2 * t * (l t) ^ 2 ≤ k := by
  let g : ℝ → ℝ := fun u => ((l u) ^ 2)⁻¹ - 2 * u / k
  have hg : ∀ u, 0 ≤ u → HasDerivAt g (-(2 * l u * l' u) / ((l u) ^ 2) ^ 2 - 2 / k) u := by
    intro u hu
    have h := ((hd u hu).pow 2).inv (pow_ne_zero 2 (hpos u hu).ne')
    have h2 := ((hasDerivAt_id u).const_mul 2).div_const k
    have e : g = (l ^ 2)⁻¹ - fun x => 2 * id x / k := by funext x; simp [g]
    rw [e]
    exact (h.sub h2).congr_deriv (by simp)
  have hm : MonotoneOn g (Set.Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun u hu => (hg u hu).continuousAt.continuousWithinAt) ?_ ?_
    · intro u hu
      rw [interior_Ici] at hu
      exact (hg u (le_of_lt hu)).differentiableAt.differentiableWithinAt
    · intro u hu
      rw [interior_Ici] at hu
      have hu' : (0:ℝ) ≤ u := le_of_lt hu
      rw [(hg u hu').deriv, sub_nonneg, div_le_div_iff₀ hk (by have := hpos u hu'; positivity)]
      have h := hl u hu'
      rw [le_div_iff₀ hk] at h
      nlinarith [mul_le_mul_of_nonneg_left h (hpos u hu').le]
  have h0 := hm (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 ht) ht
  have hi : 0 < ((l 0) ^ 2)⁻¹ := by have := hpos 0 le_rfl; positivity
  have h3 : 2 * t / k ≤ ((l t) ^ 2)⁻¹ := by
    have h0' : ((l 0) ^ 2)⁻¹ - 2 * 0 / k ≤ ((l t) ^ 2)⁻¹ - 2 * t / k := h0
    rw [mul_zero, zero_div, sub_zero] at h0'
    linarith
  have hq : 0 < (l t) ^ 2 := by have := hpos t ht; positivity
  rw [div_le_iff₀ hk, inv_mul_eq_div, le_div_iff₀ hq] at h3
  exact h3

end BamdpFreshDraw

#print axioms BamdpFreshDraw.price_falls
#print axioms BamdpFreshDraw.price_decay
