import BamdpDrawn

/-!
# One hill, also when looking and using are the same acts

A body acts by `G t θ̂ + w`: what it holds best by what it knows, `θ̂` the mean of the hidden, and a departure `w` of covariance `U t`. The WHOLE act shows the hidden. So what is known after the turn hangs on what was known before it, for the better it is known, the more the acts of use move with the hidden, and show it by the way.

`M` is the mean square of the hidden at birth. `S t` is what is known at turn `t`, with what each turn shows put at its mean: `S (t + 1) = S t + U t + G (M - (S t)⁻¹) Gᵀ`. `life` is the price of the departures and what not knowing costs, by `S`.

* `ahead`: let what is known go by chance, `R o t`, gaining in the mean at each turn what a whole act shows in the mean. Then its mean is never above `S t`.
* `at_least`: so no agent of this kind loses less in the mean than `life`.
* `one_hill`: and `life` at a mean of shapes is at most the mean of the lives: it is convex in the shapes of all turns at once.
* `no_false_top`: if no small step from `U` towards `U'` helps, `U'` is no better.

**Reading.** That use shows things by the way does not spoil the hill. In the bound news from use saves departures, and looking and using aren't told apart.

## Limits

* **The top of this hill is a poor guide to how far to look.** `S` credits use with news in ALL directions, `G (M - S⁻¹) Gᵀ`; a real life sees only along its own `G θ̂`. In a small simulated case (2 directions, looks falling off like `1 / √t`) the least of `life` went from 10 to 14 between 100 and 1000 turns, and the least true loss from 22 to 59. The shape best by `life` lost 101 there.
* Finitely many outcomes in Lean.
* As in `BamdpShapeConvex`, `life` is a BOUND for an agent that draws one act a turn, and not its return, which can have false tops. How near the two are is shown for looks apart (`BamdpDrawn`) and not here. Here the acts of use aren't small, so I don't know that they are near.
* `G` is given and use is `G θ̂`: the best act for now under a quadratic pay, by hand. An agent whose use leans off that to look is taken in by `U` only if it leans by chance.
* That `R` gains so (`gains`) is by hand: from `R (t + 1) = R t + act actᵀ` for normal noise and prior, `E θ̂ θ̂ᵀ = M - E R⁻¹`, and a departure that has mean nought whatever was seen.
* Linear, near the old way, noise 1; prices and what matters don't hang on what was seen.
* Found by an independent reader of `BamdpSameActs`, who gave the argument.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SharedHill
open ShapeConvex

variable {d ι Ω : Type*} [Fintype d] [DecidableEq d] [Fintype ι] [Fintype Ω]

/-- What is known, each turn's news at its mean. -/
noncomputable def S (Λ M : Matrix d d ℝ) (G U : ℕ → Matrix d d ℝ) : ℕ → Matrix d d ℝ
  | 0 => Λ
  | t + 1 => S Λ M G U t + U t + G t * (M - (S Λ M G U t)⁻¹) * (G t)ᵀ

/-- What the life loses by it. -/
noncomputable def life (Λ M : Matrix d d ℝ) (G A : ℕ → Matrix d d ℝ) (x : ℕ → ι → d → ℝ) (T : ℕ) (U : ℕ → Matrix d d ℝ) : ℝ :=
  ∑ t ∈ range T, ((A t * U t).trace / 2 + ∑ i, doubt (S Λ M G U t) (x t i))

/-- More known, less doubt. -/
lemma less {P Q : Matrix d d ℝ} (hP : P.PosDef) (hQ : Q.PosDef) (h : ∀ y, y ⬝ᵥ P *ᵥ y ≤ y ⬝ᵥ Q *ᵥ y) (x : d → ℝ) : doubt Q x ≤ doubt P x := by
  rw [← reached hQ]
  exact (sub_le_sub_left (h _) _).trans (below hP x _)

/-- Doubt at more than the mean of what is known. -/
lemma jensen {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) (p1 : ∑ o, p o = 1) {R : Ω → Matrix d d ℝ} (hR : ∀ o, (R o).PosDef) {Q : Matrix d d ℝ} (hQ : Q.PosDef)
    (h : ∀ y, ∑ o, p o * (y ⬝ᵥ R o *ᵥ y) ≤ y ⬝ᵥ Q *ᵥ y) (x : d → ℝ) : doubt Q x ≤ ∑ o, p o * doubt (R o) x := by
  rw [← reached hQ]
  set y := Q⁻¹ *ᵥ x
  have h1 := sum_le_sum fun o (_ : o ∈ (univ : Finset Ω)) => mul_le_mul_of_nonneg_left (below (hR o) x y) (p0 o)
  simp only [mul_sub, sum_sub_distrib, ← sum_mul, p1, one_mul] at h1
  linarith [h y]

variable {Λ M : Matrix d d ℝ} {G U : ℕ → Matrix d d ℝ}

lemma next (t : ℕ) (y : d → ℝ) : y ⬝ᵥ S Λ M G U (t + 1) *ᵥ y = y ⬝ᵥ S Λ M G U t *ᵥ y + y ⬝ᵥ U t *ᵥ y + (((G t)ᵀ *ᵥ y) ⬝ᵥ M *ᵥ ((G t)ᵀ *ᵥ y) - doubt (S Λ M G U t) ((G t)ᵀ *ᵥ y)) := by
  have e : y ⬝ᵥ (G t * (M - (S Λ M G U t)⁻¹) * (G t)ᵀ) *ᵥ y = ((G t)ᵀ *ᵥ y) ⬝ᵥ (M - (S Λ M G U t)⁻¹) *ᵥ ((G t)ᵀ *ᵥ y) := by
    rw [← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec y (G t), ← mulVec_transpose]
  rw [S, add_mulVec, add_mulVec, dotProduct_add, dotProduct_add, e, sub_mulVec, dotProduct_sub]
  rfl

variable (hΛ : Λ.PosDef) (sM : M.IsHermitian) (hM : ∀ y, doubt Λ y ≤ y ⬝ᵥ M *ᵥ y)
include hΛ sM hM

/-- It stays above what was known at birth. -/
lemma grows (hU : ∀ t, (U t).PosSemidef) (t : ℕ) : (S Λ M G U t).PosDef ∧ ∀ y, y ⬝ᵥ Λ *ᵥ y ≤ y ⬝ᵥ S Λ M G U t *ᵥ y := by
  induction t with
  | zero => exact ⟨hΛ, fun y => le_rfl⟩
  | succ t ih =>
    obtain ⟨hS, hl⟩ := ih
    have up : ∀ y, y ⬝ᵥ S Λ M G U t *ᵥ y ≤ y ⬝ᵥ S Λ M G U (t + 1) *ᵥ y := fun y => by
      rw [next]
      have h1 : 0 ≤ y ⬝ᵥ U t *ᵥ y := by simpa using (hU t).dotProduct_mulVec_nonneg y
      have h2 := (less hΛ hS hl ((G t)ᵀ *ᵥ y)).trans (hM _)
      linarith
    refine ⟨PosDef.of_dotProduct_mulVec_pos ?_ fun y hy => ?_, fun y => (hl y).trans (up y)⟩
    · rw [S]
      refine (hS.isHermitian.add (hU t).isHermitian).add ?_
      have := isHermitian_mul_mul_conjTranspose (G t) (sM.sub hS.inv.isHermitian)
      simpa [conjTranspose_eq_transpose_of_trivial] using this
    · have := hS.dotProduct_mulVec_pos hy
      simp only [star_trivial] at this ⊢
      exact this.trans_le (up y)

variable (hU : ∀ t, (U t).PosSemidef) {p : Ω → ℝ} (p0 : ∀ o, 0 ≤ p o) (p1 : ∑ o, p o = 1) {R : Ω → ℕ → Matrix d d ℝ} (hR : ∀ o t, (R o t).PosDef)
  (birth : ∀ o, R o 0 = Λ)
  (gains : ∀ t y, ∑ o, p o * (y ⬝ᵥ R o (t + 1) *ᵥ y) = ∑ o, p o * (y ⬝ᵥ R o t *ᵥ y) + y ⬝ᵥ U t *ᵥ y + (((G t)ᵀ *ᵥ y) ⬝ᵥ M *ᵥ ((G t)ᵀ *ᵥ y) - ∑ o, p o * doubt (R o t) ((G t)ᵀ *ᵥ y)))
include hU p0 p1 hR birth gains

/-- **What is known by chance is in the mean never above.** -/
theorem ahead (t : ℕ) (y : d → ℝ) : ∑ o, p o * (y ⬝ᵥ R o t *ᵥ y) ≤ y ⬝ᵥ S Λ M G U t *ᵥ y := by
  induction t generalizing y with
  | zero => simp only [birth, S, ← sum_mul, p1, one_mul, le_refl]
  | succ t ih =>
    rw [gains, next]
    have := jensen p0 p1 (fun o => hR o t) (grows (G := G) hΛ sM hM hU t).1 ih ((G t)ᵀ *ᵥ y)
    linarith [ih y]

/-- **No agent of this kind loses less.** -/
theorem at_least (A : ℕ → Matrix d d ℝ) (x : ℕ → ι → d → ℝ) (T : ℕ) :
    life Λ M G A x T U ≤ ∑ t ∈ range T, ((A t * U t).trace / 2 + ∑ i, ∑ o, p o * doubt (R o t) (x t i)) :=
  sum_le_sum fun t _ => add_le_add le_rfl (sum_le_sum fun i _ => jensen p0 p1 (fun o => hR o t) (grows hΛ sM hM hU t).1 (ahead hΛ sM hM hU p0 p1 hR birth gains t) (x t i))

omit hU hR birth gains in
/-- **One hill.** -/
theorem one_hill (A : ℕ → Matrix d d ℝ) (x : ℕ → ι → d → ℝ) (T : ℕ) {V : Ω → ℕ → Matrix d d ℝ} (hV : ∀ o t, (V o t).PosSemidef) :
    life Λ M G A x T (fun t => ∑ o, p o • V o t) ≤ ∑ o, p o * life Λ M G A x T (V o) := by
  have hm : ∀ t, (∑ o, p o • V o t).PosSemidef := fun t => posSemidef_sum _ fun o _ => (hV o t).smul (p0 o)
  have h := at_least (ι := ι) (G := G) hΛ sM hM hm p0 p1 (R := fun o => S Λ M G (V o)) (fun o t => (grows hΛ sM hM (hV o) t).1) (fun o => rfl) (fun t y => by
    simp only [next, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib, ← sum_mul, p1, one_mul, sum_mulVec, dotProduct_sum, smul_mulVec, dotProduct_smul, smul_eq_mul]) A x T
  refine h.trans (le_of_eq ?_)
  have tr : ∀ t, (A t * ∑ o, p o • V o t).trace / 2 = ∑ o, p o * ((A t * V o t).trace / 2) := fun t => by
    rw [Matrix.mul_sum, trace_sum, sum_div]
    exact sum_congr rfl fun o _ => by rw [Matrix.mul_smul, trace_smul, smul_eq_mul]; ring
  unfold life
  simp_rw [tr, mul_sum]
  rw [sum_comm (s := (univ : Finset Ω))]
  refine sum_congr rfl fun t _ => ?_
  simp only [mul_add, sum_add_distrib, mul_sum]
  rw [sum_comm (s := (univ : Finset ι))]

omit hU p0 p1 hR birth gains in
/-- **No false top.** -/
theorem no_false_top (A : ℕ → Matrix d d ℝ) (x : ℕ → ι → d → ℝ) (T : ℕ) {V W : ℕ → Matrix d d ℝ} (hV : ∀ t, (V t).PosSemidef) (hW : ∀ t, (W t).PosSemidef)
    (still : ∃ e : ℝ, 0 < e ∧ e ≤ 1 ∧ life Λ M G A x T V ≤ life Λ M G A x T fun t => (1 - e) • V t + e • W t) : life Λ M G A x T V ≤ life Λ M G A x T W := by
  obtain ⟨e, e0, e1, h⟩ := still
  have m := one_hill (G := G) hΛ sM hM (p := fun o : Bool => if o then e else 1 - e) (fun o => by cases o <;> simp <;> linarith) (by simp) A x T (V := fun o => if o then W else V) (fun o => by cases o <;> simpa using by assumption)
  simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false] at m
  have c : (fun t => e • W t + (1 - e) • V t) = fun t => (1 - e) • V t + e • W t := funext fun t => add_comm _ _
  rw [c] at m
  have := h.trans m
  nlinarith

end SharedHill
end Bamdp
#print axioms Bamdp.SharedHill.ahead
#print axioms Bamdp.SharedHill.at_least
#print axioms Bamdp.SharedHill.one_hill
#print axioms Bamdp.SharedHill.no_false_top
