import BamdpLearntAnyway
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Tactic

/-!
# A body whose answer to acts is not known: a ceiling for all, reached with no noise

`x' = A x + W a + noise`, pay `c · x' - a · a / 2`, `n` turns left, then nothing. `A` and `c` are known and may change
with the turn. `W` is not known: its rows are Gaussian with means the rows of `M` and one sureness `P`. So the state is
what is seen, `x`, and the agent's own weights, `(M, P)`. `J` is the Bellman sum over that state for one way of acting,
which may heed all that came before.

* `at_most`: no way of acting forecasts more than `V`, whatever the noise. `V` is closed: `b i` is what a unit of landing
  is worth to the end with `i` turns left, and
  `V = B n · x + 1/2 Σ_{i<n} (|b i M|² + |b i|² most (n-1-i) P)`.
  `most j P` is the most doubt that `j` looks can take away: the sum of the `j` greatest eigenvalues of `P`
  (`most_next` takes them off one at a time).
* `nearly`: with no noise and nothing known yet, the act `b M + ε e`, `e` the way least known, falls short of `V` by
  just `n ε² / 2`, for any `ε ≠ 0`. So `V` is the least upper bound THERE. Elsewhere it is only a ceiling: with noise, or with `M * P ≠ 0`, where use of what is half known
  spoils looks (`P = diag(1, .1)`, `M = (0, 1)`, two turns: 1.5 against a best of 1.272). What to try, and in what order, comes from the one
  sum. The size does not: smaller is always better and nought is worth nothing.

The bound and the way of acting are Astra's.

Limits. `W` meets the act only, not the place; pay is linear in the place. `nearly` needs `M * P = 0`: what is known is
known for sure. That a landing is `A x + M a + √width z` with `z` fresh, and that the memory's write is then the exact belief,
is put into `J` and not proved here (it is `Kda` and `Gauss`). Of `z` only mean nought and covariance one are used.
A rival's forecast must exist (`Sound`). One `P` for all outputs needs noise alike and independent in each.
-/

namespace BamdpExactBody

open Finset Matrix MeasureTheory BamdpWorthOfLearning
open scoped MatrixOrder

variable {k d : Type*} [Fintype k] [DecidableEq k] [Fintype d] [DecidableEq d]

/-! ### Doubt that looks can take away -/

omit [DecidableEq k] in
lemma dot_sym {P : Matrix k k ℝ} (h : P.PosSemidef) (x y : k → ℝ) : x ⬝ᵥ P *ᵥ y = y ⬝ᵥ P *ᵥ x := by
  rw [dotProduct_mulVec, ← mulVec_transpose, BamdpLearntAnyway.sym h, dotProduct_comm]

omit [DecidableEq k] in
lemma nn {P : Matrix k k ℝ} (h : P.PosSemidef) (x : k → ℝ) : 0 ≤ x ⬝ᵥ P *ᵥ x := by
  simpa using h.dotProduct_mulVec_nonneg x

omit [DecidableEq k] in
lemma psd {P : Matrix k k ℝ} (s : Pᵀ = P) (h : ∀ x, 0 ≤ x ⬝ᵥ P *ᵥ x) : P.PosSemidef :=
  PosSemidef.of_dotProduct_mulVec_nonneg (by simpa [IsHermitian] using s) (by simpa using h)

omit [DecidableEq k] in
lemma cauchy {P : Matrix k k ℝ} (h : P.PosSemidef) (x y : k → ℝ) :
    (x ⬝ᵥ P *ᵥ y) ^ 2 ≤ (x ⬝ᵥ P *ᵥ x) * (y ⬝ᵥ P *ᵥ y) := by
  have q : ∀ t : ℝ, 0 ≤ (y ⬝ᵥ P *ᵥ y) * (t * t) + (2 * (x ⬝ᵥ P *ᵥ y)) * t + x ⬝ᵥ P *ᵥ x := by
    intro t
    have := nn h (x + t • y)
    simp only [mulVec_add, mulVec_smul, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct,
      smul_eq_mul, dot_sym h y x] at this
    linarith
  have := discrim_le_zero q
  rw [discrim] at this
  linarith

omit [DecidableEq k] in
lemma quad_outer (u x : k → ℝ) : x ⬝ᵥ vecMulVec u u *ᵥ x = (u ⬝ᵥ x) ^ 2 := by
  rw [vecMulVec_mulVec, dotProduct_smul, dotProduct_comm x u]; simp [sq]

omit [DecidableEq k] in
lemma left_psd {v : ℝ} (hv : 0 ≤ v) {P : Matrix k k ℝ} (h : P.PosSemidef) (f : k → ℝ) :
    (left v P f).PosSemidef := by
  refine psd ?_ fun x => ?_
  · simp [left, transpose_sub, transpose_smul, transpose_vecMulVec, BamdpLearntAnyway.sym h]
  · have c := cauchy h x f
    have a := nn h x
    have b := nn h f
    simp only [left, sub_mulVec, smul_mulVec, dotProduct_sub, dotProduct_smul, quad_outer, smul_eq_mul, width]
    rw [dotProduct_comm (P *ᵥ f) x, sub_nonneg]
    rcases (add_nonneg hv b).eq_or_lt with e | e
    · rw [← e]; simpa using a
    · rw [inv_mul_le_iff₀ e]; nlinarith

omit [DecidableEq k] in
lemma tr_outer (Q : Matrix k k ℝ) (u : k → ℝ) : (Q * vecMulVec u u).trace = u ⬝ᵥ Q *ᵥ u := by
  rw [mul_vecMulVec, trace_vecMulVec, dotProduct_comm]

/-- Shares of the ways of acting that `r` looks can cover. -/
def Share (r : ℝ) (Q : Matrix k k ℝ) : Prop := Q.PosSemidef ∧ (1 - Q).PosSemidef ∧ Q.trace ≤ r

/-- The most doubt that `n` looks can take away. -/
noncomputable def most (n : ℕ) (P : Matrix k k ℝ) : ℝ := sSup {r | ∃ Q, Share (n : ℝ) Q ∧ r = (Q * P).trace}

variable {P : Matrix k k ℝ}

lemma tr_mono {Q R : Matrix k k ℝ} (h : P.PosSemidef) (l : (R - Q).PosSemidef) :
    (Q * P).trace ≤ (R * P).trace := by
  have := BamdpLearntAnyway.trace_pos l h
  rw [sub_mul, trace_sub] at this; linarith

lemma le_most (h : P.PosSemidef) {n : ℕ} {Q : Matrix k k ℝ} (q : Share (n : ℝ) Q) : (Q * P).trace ≤ most n P := by
  refine le_csSup ⟨(1 * P).trace, ?_⟩ ⟨Q, q, rfl⟩
  rintro _ ⟨R, r, rfl⟩
  exact tr_mono h r.2.1

lemma most_le {n : ℕ} {r : ℝ} (h : ∀ Q, Share (n : ℝ) Q → (Q * P).trace ≤ r) : most n P ≤ r := by
  refine csSup_le ⟨_, 0, ⟨.zero, by simpa using PosSemidef.one, by simp⟩, rfl⟩ ?_
  rintro _ ⟨Q, q, rfl⟩
  exact h Q q

lemma most_zero : most 0 P = 0 := by
  have z : ∀ Q : Matrix k k ℝ, Share ((0 : ℕ) : ℝ) Q → Q = 0 := fun Q q =>
    q.1.trace_eq_zero_iff.1 (le_antisymm (by simpa using q.2.2) q.1.trace_nonneg)
  have : {r | ∃ Q, Share ((0 : ℕ) : ℝ) Q ∧ r = (Q * P).trace} = {0} := by
    ext r; constructor
    · rintro ⟨Q, q, rfl⟩; simp [z Q q]
    · rintro rfl; exact ⟨0, ⟨.zero, by simpa using PosSemidef.one, by simp⟩, by simp⟩
  rw [most, this, csSup_singleton]

/-- **One look and `n` more take no more than `n + 1` looks can.** -/
lemma one_more {u : k → ℝ} (h : (P - vecMulVec u u).PosSemidef) (n : ℕ) :
    most n (P - vecMulVec u u) + u ⬝ᵥ u ≤ most (n + 1) P := by
  have hP : P.PosSemidef := by simpa using h.add (BamdpLearntAnyway.square u)
  rw [← le_sub_iff_add_le]
  refine most_le fun Q ⟨q0, q1, qt⟩ => ?_
  rw [le_sub_iff_add_le]
  set S := 1 - Q with hS
  set w := u ⬝ᵥ S *ᵥ u with hw
  have w0 : 0 ≤ w := nn q1 u
  have L := left_psd le_rfl q1 u
  have eL : left 0 S u = S - w⁻¹ • vecMulVec (S *ᵥ u) (S *ᵥ u) := by simp [left, width, hw]
  have dR : (1 - left 0 S u) - Q = w⁻¹ • vecMulVec (S *ᵥ u) (S *ᵥ u) := by rw [eL, hS]; abel
  have pd : ((1 - left 0 S u) - Q).PosSemidef := by
    rw [dR]; exact (BamdpLearntAnyway.square _).smul (inv_nonneg.2 w0)
  -- a share meets itself at most once
  have sq1 : S *ᵥ u ⬝ᵥ S *ᵥ u ≤ w := by
    have c := cauchy q1 (S *ᵥ u) u
    have t : (S *ᵥ u) ⬝ᵥ S *ᵥ (S *ᵥ u) ≤ S *ᵥ u ⬝ᵥ S *ᵥ u := by
      have := nn q0 (S *ᵥ u)
      have e : ∀ x, Q *ᵥ x = x - S *ᵥ x := fun x => by rw [hS, sub_mulVec, one_mulVec, sub_sub_cancel]
      rw [e, dotProduct_sub] at this; linarith
    rw [← hw] at c
    have g : 0 ≤ S *ᵥ u ⬝ᵥ S *ᵥ u := by simpa using dotProduct_star_self_nonneg (S *ᵥ u)
    rcases g.eq_or_lt with e | e
    · rw [← e]; exact w0
    · nlinarith [mul_le_mul_of_nonneg_right t w0]
  have R : Share ((n + 1 : ℕ) : ℝ) (1 - left 0 S u) := by
    refine ⟨by simpa using pd.add q0, by simpa using L, ?_⟩
    have : (1 - left 0 S u).trace = Q.trace + w⁻¹ * (S *ᵥ u ⬝ᵥ S *ᵥ u) := by
      rw [← sub_add_cancel (1 - left 0 S u) Q, dR, trace_add, trace_smul, trace_vecMulVec, smul_eq_mul, add_comm]
    rw [this]; push_cast
    have : w⁻¹ * (S *ᵥ u ⬝ᵥ S *ᵥ u) ≤ 1 := by
      rcases w0.eq_or_lt with e | e
      · rw [← e]; simp
      · rw [inv_mul_le_iff₀ e]; linarith
    linarith
  have full : u ⬝ᵥ (1 - left 0 S u) *ᵥ u = u ⬝ᵥ u := by
    rw [eL, sub_mulVec, one_mulVec, sub_mulVec, smul_mulVec, dotProduct_sub, dotProduct_sub, dotProduct_smul,
      quad_outer, dotProduct_comm (S *ᵥ u) u, ← hw, smul_eq_mul]
    rcases eq_or_ne w 0 with e | e
    · rw [e]; simp
    · field_simp; ring
  calc (Q * (P - vecMulVec u u)).trace + u ⬝ᵥ u
      ≤ ((1 - left 0 S u) * (P - vecMulVec u u)).trace + u ⬝ᵥ (1 - left 0 S u) *ᵥ u := by
        rw [full]; exact add_le_add_left (tr_mono h pd) _
    _ = ((1 - left 0 S u) * P).trace := by rw [mul_sub, trace_sub, tr_outer]; ring
    _ ≤ _ := le_most hP R

/-- `e` is a way least known, and `l` how much is not known of it. -/
structure Least (P : Matrix k k ℝ) (l : ℝ) (e : k → ℝ) : Prop where
  one : e ⬝ᵥ e = 1
  way : P *ᵥ e = l • e
  top : (l • (1 : Matrix k k ℝ) - P).PosSemidef

lemma Least.nonneg {l : ℝ} {e : k → ℝ} (h : Least P l e) (hP : P.PosSemidef) : 0 ≤ l := by
  have := nn hP e; rwa [h.way, dotProduct_smul, h.one, smul_eq_mul, mul_one] at this

lemma exists_least [Nonempty k] (hP : P.PosSemidef) : ∃ q : ℝ × (k → ℝ), Least P q.1 q.2 := by
  have H := hP.isHermitian
  obtain ⟨i, hi⟩ := Finite.exists_max H.eigenvalues
  refine ⟨(H.eigenvalues i, ⇑(H.eigenvectorBasis i)), ?_, H.mulVec_eigenvectorBasis i, ?_⟩
  · have := H.eigenvectorBasis.orthonormal.1 i
    have h2 := EuclideanSpace.norm_sq_eq (H.eigenvectorBasis i)
    rw [this] at h2
    simp only [Real.norm_eq_abs, sq_abs, one_pow] at h2
    rw [h2, dotProduct]
    exact sum_congr rfl fun j _ => (sq _).symm
  · have : H.eigenvalues i • (1 : Matrix k k ℝ) - P
        = (H.eigenvectorUnitary : Matrix k k ℝ) * diagonal (fun j => H.eigenvalues i - H.eigenvalues j)
          * star (H.eigenvectorUnitary : Matrix k k ℝ) := by
      have s := H.spectral_theorem
      have u : (H.eigenvectorUnitary : Matrix k k ℝ) * star (H.eigenvectorUnitary : Matrix k k ℝ) = 1 :=
        Unitary.coe_mul_star_self _
      have e : diagonal (fun j => H.eigenvalues i - H.eigenvalues j)
          = H.eigenvalues i • (1 : Matrix k k ℝ) - diagonal H.eigenvalues := by
        ext a b; by_cases c : a = b <;> simp [c, diagonal]
      rw [e, mul_sub, sub_mul, mul_smul_comm, mul_one, smul_mul_assoc, u]
      simpa [Unitary.conjStarAlgAut_apply, Function.comp_def] using s
    rw [this]
    exact (PosSemidef.diagonal fun j => sub_nonneg.2 (hi j)).mul_mul_conjTranspose_same _

/-- **The most that `n + 1` looks can take is had by looking the least known way first.** -/
theorem most_next (hP : P.PosSemidef) {l : ℝ} {e : k → ℝ} (h : Least P l e)
    (h' : (P - l • vecMulVec e e).PosSemidef) (n : ℕ) :
    most (n + 1) P = l + most n (P - l • vecMulVec e e) := by
  have l0 := h.nonneg hP
  refine le_antisymm (most_le fun R ⟨r0, r1, rt⟩ => ?_) ?_
  · set E : Matrix k k ℝ := 1 - vecMulVec e e with hE
    set P' := P - l • vecMulVec e e with hP'
    set ρ := e ⬝ᵥ R *ᵥ e with hρ
    have ρ1 : ρ ≤ 1 := by
      have := nn r1 e; rw [sub_mulVec, one_mulVec, dotProduct_sub, h.one] at this; linarith
    have Et : Eᵀ = E := by simp [hE, transpose_vecMulVec]
    have P'e : P' *ᵥ e = 0 := by
      rw [hP', sub_mulVec, h.way, smul_mulVec, vecMulVec_mulVec, h.one]; simp
    have PE : P' * E = P' := by
      rw [hE, mul_sub, mul_one, mul_vecMulVec, P'e]; simp
    have EP : E * P' = P' := by
      have := congrArg transpose PE
      rwa [transpose_mul, Et, BamdpLearntAnyway.sym h'] at this
    have EE : E * E = E := by
      have : vecMulVec e e * vecMulVec e e = vecMulVec e e := by
        rw [vecMulVec_mul_vecMulVec, h.one, one_smul]
      rw [hE, mul_sub, mul_one, sub_mul, one_mul, this]; abel
    set R' := E * R * E with hR'
    have r'0 : R'.PosSemidef := by
      have := r0.mul_mul_conjTranspose_same E
      rwa [conjTranspose_eq_transpose_of_trivial, Et] at this
    have r'1 : (1 - R').PosSemidef := by
      have a := r1.mul_mul_conjTranspose_same E
      rw [conjTranspose_eq_transpose_of_trivial, Et] at a
      have b := a.add (BamdpLearntAnyway.square e)
      rw [mul_sub E, mul_one, sub_mul E (E * R) E, EE, ← hR'] at b
      convert b using 1
      rw [hE]; abel
    have trR' : R'.trace = R.trace - ρ := by
      rw [hR', trace_mul_comm, ← mul_assoc, EE, trace_mul_comm, hE, mul_sub, mul_one, trace_sub, tr_outer]
    have trP' : (R' * P').trace = (R * P').trace := by
      rw [hR', mul_assoc, EP, mul_assoc, trace_mul_comm, mul_assoc, PE]
    have trR : (R * P).trace = (R * P').trace + l * ρ := by
      have : P = P' + l • vecMulVec e e := by rw [hP']; abel
      conv_lhs => rw [this, mul_add, trace_add, mul_smul_comm, trace_smul, tr_outer, smul_eq_mul]
    have cap : (R' * P').trace ≤ l * R'.trace := by
      have a := BamdpLearntAnyway.trace_pos r'0 (h.top.add ((BamdpLearntAnyway.square e).smul l0))
      have : l • (1 : Matrix k k ℝ) - P + l • vecMulVec e e = l • 1 - P' := by rw [hP']; abel
      rw [this, mul_sub, trace_sub, mul_smul_comm, mul_one, trace_smul, smul_eq_mul] at a
      linarith
    have t0 := r'0.trace_nonneg
    push_cast at rt
    rw [trR, ← trP']
    have s0 : 0 ≤ (n : ℝ) + 1 - ρ := by have : (0 : ℝ) ≤ n := n.cast_nonneg; linarith
    rcases s0.eq_or_lt with s | s
    · have : R'.trace = 0 := le_antisymm (by linarith) t0
      have m0 : 0 ≤ most n P' := by
        simpa using le_most h' (n := n) (Q := 0) ⟨.zero, by simpa using PosSemidef.one, by simp⟩
      rw [this] at cap
      nlinarith
    · set c := (n : ℝ) / (n + 1 - ρ) with hc
      have c0 : 0 ≤ c := div_nonneg n.cast_nonneg s0
      have cs : c * (n + 1 - ρ) = n := div_mul_cancel₀ _ s.ne'
      have c1 : c ≤ 1 := by rw [hc, div_le_one s]; linarith
      have q : Share (n : ℝ) (c • R') := by
        refine ⟨r'0.smul c0, ?_, ?_⟩
        · have := r'1.add (r'0.smul (sub_nonneg.2 c1))
          convert this using 1
          rw [sub_smul, one_smul]; abel
        · rw [trace_smul, smul_eq_mul]; nlinarith
      have a := le_most h' q
      rw [smul_mul_assoc, trace_smul, smul_eq_mul] at a
      have b : (1 - c) * (R' * P').trace ≤ l * (1 - ρ) := by
        have : (1 - c) * (R' * P').trace ≤ (1 - c) * (l * (n + 1 - ρ)) :=
          mul_le_mul_of_nonneg_left (cap.trans (mul_le_mul_of_nonneg_left (by linarith) l0)) (sub_nonneg.2 c1)
        have e2 : (1 - c) * (l * (n + 1 - ρ)) = l * (1 - ρ) := by linear_combination (-l) * cs
        linarith
      linarith
  · have e1 : vecMulVec (√l • e) (√l • e) = l • vecMulVec e e := by
      rw [smul_vecMulVec, vecMulVec_smul, smul_smul, Real.mul_self_sqrt l0]
    have := one_more (P := P) (u := √l • e) (by rw [e1]; exact h') n
    rw [e1, smul_dotProduct, dotProduct_smul, h.one, smul_eq_mul, smul_eq_mul, mul_one, Real.mul_self_sqrt l0] at this
    linarith

/-! ### The one sum over what is seen and the weights -/

/-- A fresh surprise: mean nought, covariance one. -/
structure Fresh (μ : Measure (d → ℝ)) : Prop where
  prob : IsProbabilityMeasure μ
  int : ∀ i, Integrable (fun z => z i) μ
  mean : ∀ i, ∫ z, z i ∂μ = 0
  int2 : ∀ i j, Integrable (fun z => z i * z j) μ
  cov : ∀ i j, ∫ z, z i * z j ∂μ = if i = j then 1 else 0

variable {μ : Measure (d → ℝ)}

omit [DecidableEq d] in
lemma sq_sum (b z : d → ℝ) : (b ⬝ᵥ z) ^ 2 = ∑ i, ∑ j, b i * b j * (z i * z j) := by
  rw [dotProduct, sq, sum_mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

lemma Fresh.int_dot (h : Fresh μ) (b : d → ℝ) : Integrable (fun z => b ⬝ᵥ z) μ :=
  integrable_finsetSum _ fun i _ => (h.int i).const_mul _

lemma Fresh.dot (h : Fresh μ) (b : d → ℝ) : ∫ z, b ⬝ᵥ z ∂μ = 0 := by
  simp only [dotProduct]
  rw [integral_finsetSum _ fun i _ => (h.int i).const_mul _]
  simp [integral_const_mul, h.mean]

lemma Fresh.int_sq (h : Fresh μ) (b : d → ℝ) : Integrable (fun z => (b ⬝ᵥ z) ^ 2) μ := by
  simp only [sq_sum]
  exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (h.int2 i j).const_mul _

lemma Fresh.sq (h : Fresh μ) (b : d → ℝ) : ∫ z, (b ⬝ᵥ z) ^ 2 ∂μ = b ⬝ᵥ b := by
  simp only [sq_sum]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (h.int2 i j).const_mul _]
  simp_rw [integral_finsetSum _ fun j _ => (h.int2 _ j).const_mul _, integral_const_mul, h.cov]
  simp [dotProduct]

/-- How a landing moves the readout: along the surprise and what the act was unsure of. -/
noncomputable def told (v : ℝ) (P : Matrix k k ℝ) (a : k → ℝ) : k → ℝ := (√(width v P a))⁻¹ • (P *ᵥ a)

/-- A way of acting: turns left after this one, all surprises so far, place, readout, sureness. -/
abbrev Way (d k : Type*) := ℕ → List (d → ℝ) → (d → ℝ) → Matrix d k ℝ → Matrix k k ℝ → k → ℝ

variable (v : ℝ) (A : ℕ → Matrix d d ℝ) (c : ℕ → d → ℝ) (μ)

/-- Where the act is foreseen to land. -/
def aim (n : ℕ) (x : d → ℝ) (M : Matrix d k ℝ) (a : k → ℝ) : d → ℝ := A n *ᵥ x + M *ᵥ a

/-- **What a way of acting forecasts to the end**, by the exact belief. -/
noncomputable def J (π : Way d k) : ℕ → List (d → ℝ) → (d → ℝ) → Matrix d k ℝ → Matrix k k ℝ → ℝ
  | 0, _, _, _, _ => 0
  | n + 1, h, x, M, P =>
    let a := π n h x M P
    c n ⬝ᵥ aim A n x M a - a ⬝ᵥ a / 2
      + ∫ z, J π n (z :: h) (aim A n x M a + √(width v P a) • z) (M + vecMulVec z (told v P a)) (left v P a) ∂μ

/-- The forecast exists at every turn. -/
def Sound (π : Way d k) : ℕ → List (d → ℝ) → (d → ℝ) → Matrix d k ℝ → Matrix k k ℝ → Prop
  | 0, _, _, _, _ => True
  | n + 1, h, x, M, P =>
    let a := π n h x M P
    Integrable (fun z => J μ v A c π n (z :: h) (aim A n x M a + √(width v P a) • z)
        (M + vecMulVec z (told v P a)) (left v P a)) μ
      ∧ ∀ z, Sound π n (z :: h) (aim A n x M a + √(width v P a) • z) (M + vecMulVec z (told v P a)) (left v P a)

/-- What a unit of place is worth with `n` turns left. -/
def B : ℕ → d → ℝ
  | 0 => 0
  | n + 1 => (A n)ᵀ *ᵥ (c n + B n)

/-- What a unit of landing is worth with `n` turns left after it. -/
def b (n : ℕ) : d → ℝ := c n + B A c n

/-- One turn's part: what is known of it, and what may be known by then. -/
noncomputable def part (i j : ℕ) (M : Matrix d k ℝ) (P : Matrix k k ℝ) : ℝ :=
  ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + (b A c i ⬝ᵥ b A c i) * most j P) / 2

/-- **The whole worth of a state**: what is seen, the weights, their sureness, turns left. -/
noncomputable def V (n : ℕ) (x : d → ℝ) (M : Matrix d k ℝ) (P : Matrix k k ℝ) : ℝ :=
  B A c n ⬝ᵥ x + ∑ i ∈ range n, part A c i (n - 1 - i) M P

variable {μ v A c}

omit [DecidableEq k] [DecidableEq d] in
lemma write_sq (g : d → ℝ) (M : Matrix d k ℝ) (u : k → ℝ) (z : d → ℝ) :
    (g ᵥ* (M + vecMulVec z u)) ⬝ᵥ (g ᵥ* (M + vecMulVec z u))
      = (g ᵥ* M) ⬝ᵥ (g ᵥ* M) + 2 * ((g ᵥ* M) ⬝ᵥ u) * (g ⬝ᵥ z) + (u ⬝ᵥ u) * (g ⬝ᵥ z) ^ 2 := by
  rw [vecMul_add, vecMul_vecMulVec]
  simp only [dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, smul_eq_mul, dotProduct_comm u (g ᵥ* M)]
  ring

lemma part_step (h : Fresh μ) (i j : ℕ) (M : Matrix d k ℝ) (Q : Matrix k k ℝ) (u : k → ℝ) :
    Integrable (fun z => part A c i j (M + vecMulVec z u) Q) μ ∧
      ∫ z, part A c i j (M + vecMulVec z u) Q ∂μ
        = ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + (b A c i ⬝ᵥ b A c i) * (most j Q + u ⬝ᵥ u)) / 2 := by
  have := h.prob
  have i1 := (h.int_dot (b A c i)).const_mul (2 * ((b A c i ᵥ* M) ⬝ᵥ u))
  have i2 := (h.int_sq (b A c i)).const_mul (u ⬝ᵥ u)
  have i0 := integrable_const (μ := μ) ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M))
  have i01 : Integrable (fun z => (b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + 2 * ((b A c i ᵥ* M) ⬝ᵥ u) * (b A c i ⬝ᵥ z)) μ :=
    i0.add i1
  have i012 : Integrable (fun z => (b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + 2 * ((b A c i ᵥ* M) ⬝ᵥ u) * (b A c i ⬝ᵥ z)
      + (u ⬝ᵥ u) * (b A c i ⬝ᵥ z) ^ 2) μ := i01.add i2
  simp only [part, write_sq]
  refine ⟨(i012.add (integrable_const _)).div_const 2, ?_⟩
  rw [integral_div, integral_add i012 (integrable_const _), integral_add i01 i2,
    integral_add i0 i1, integral_const_mul, integral_const_mul, h.dot, h.sq]
  simp
  ring

lemma V_step (h : Fresh μ) (n : ℕ) (y : d → ℝ) (s : ℝ) (M : Matrix d k ℝ) (Q : Matrix k k ℝ) (u : k → ℝ) :
    Integrable (fun z => V A c n (y + s • z) (M + vecMulVec z u) Q) μ ∧
      ∫ z, V A c n (y + s • z) (M + vecMulVec z u) Q ∂μ
        = B A c n ⬝ᵥ y + ∑ i ∈ range n,
          ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + (b A c i ⬝ᵥ b A c i) * (most (n - 1 - i) Q + u ⬝ᵥ u)) / 2 := by
  have := h.prob
  have j1 := (h.int_dot (B A c n)).const_mul s
  have j0 := integrable_const (μ := μ) (B A c n ⬝ᵥ y)
  have j2 := integrable_finsetSum (range n) fun i _ => (part_step (A := A) (c := c) h i (n - 1 - i) M Q u).1
  simp only [V, dotProduct_add, dotProduct_smul, smul_eq_mul]
  have j01 : Integrable (fun z => B A c n ⬝ᵥ y + s * (B A c n ⬝ᵥ z)) μ := j0.add j1
  refine ⟨j01.add j2, ?_⟩
  rw [integral_add j01 j2, integral_add j0 j1, integral_const_mul, h.dot,
    integral_finsetSum _ fun i _ => (part_step h i (n - 1 - i) M Q u).1,
    sum_congr rfl fun i _ => (part_step h i (n - 1 - i) M Q u).2]
  simp

omit [DecidableEq k] in
lemma told_outer (hv : 0 ≤ v) (hP : P.PosSemidef) (a : k → ℝ) :
    left v P a = P - vecMulVec (told v P a) (told v P a) := by
  have : 0 ≤ width v P a := add_nonneg hv (nn hP a)
  rw [told, smul_vecMulVec, vecMulVec_smul, smul_smul, ← mul_inv, Real.mul_self_sqrt this, left]

omit [DecidableEq k] [DecidableEq d] in
/-- The turn's own pay and what the landing carries. -/
lemma turn (n : ℕ) (x : d → ℝ) (M : Matrix d k ℝ) (a : k → ℝ) :
    c n ⬝ᵥ aim A n x M a + B A c n ⬝ᵥ aim A n x M a = B A c (n + 1) ⬝ᵥ x + (b A c n ᵥ* M) ⬝ᵥ a := by
  rw [← add_dotProduct, ← b, aim, dotProduct_add, dotProduct_mulVec, dotProduct_mulVec, B, mulVec_transpose, ← b]

omit [DecidableEq d] in
lemma V_next (n : ℕ) (x : d → ℝ) (M : Matrix d k ℝ) (P : Matrix k k ℝ) :
    V A c (n + 1) x M P = B A c (n + 1) ⬝ᵥ x + (b A c n ᵥ* M) ⬝ᵥ (b A c n ᵥ* M) / 2 + ∑ i ∈ range n,
      ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M) + (b A c i ⬝ᵥ b A c i) * most (n - 1 - i + 1) P) / 2 := by
  rw [V, sum_range_succ, part]
  have : n + 1 - 1 - n = 0 := by omega
  rw [this, most_zero, mul_zero, add_zero, add_assoc, add_comm (∑ i ∈ range n, _)]
  congr 2
  refine sum_congr rfl fun i hi => ?_
  have : n + 1 - 1 - i = n - 1 - i + 1 := by have := mem_range.1 hi; omega
  rw [part, this]

/-- **No way of acting forecasts more than `V`**, whatever it heeds and however loud the noise. -/
theorem at_most (h : Fresh μ) (hv : 0 ≤ v) (π : Way d k) :
    ∀ (n : ℕ) (H : List (d → ℝ)) (x : d → ℝ) (M : Matrix d k ℝ) (P : Matrix k k ℝ), P.PosSemidef →
      Sound μ v A c π n H x M P → J μ v A c π n H x M P ≤ V A c n x M P := by
  intro n
  induction n with
  | zero => intro H x M P _ _; simp [J, V, B]
  | succ n ih =>
    intro H x M P hP ⟨s1, s2⟩
    set a := π n H x M P with ha
    have hL := left_psd hv hP a
    have hq := V_step (A := A) (c := c) h n (aim A n x M a) (√(width v P a)) M (left v P a) (told v P a)
    have hJ := (integral_mono s1 hq.1 fun z => ih _ _ _ _ hL (s2 z)).trans_eq hq.2
    have hm : ∑ i ∈ range n, ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M)
          + (b A c i ⬝ᵥ b A c i) * (most (n - 1 - i) (left v P a) + told v P a ⬝ᵥ told v P a)) / 2
        ≤ ∑ i ∈ range n, ((b A c i ᵥ* M) ⬝ᵥ (b A c i ᵥ* M)
          + (b A c i ⬝ᵥ b A c i) * most (n - 1 - i + 1) P) / 2 := by
      refine sum_le_sum fun i _ => ?_
      have o := told_outer hv hP a
      have := one_more (o ▸ hL) (n - 1 - i)
      rw [← o] at this
      have b0 : 0 ≤ b A c i ⬝ᵥ b A c i := by simpa using dotProduct_star_self_nonneg (b A c i)
      have := mul_le_mul_of_nonneg_left this b0
      linarith
    have sq : (b A c n ᵥ* M) ⬝ᵥ a - a ⬝ᵥ a / 2 ≤ (b A c n ᵥ* M) ⬝ᵥ (b A c n ᵥ* M) / 2 := by
      have := dotProduct_star_self_nonneg (b A c n ᵥ* M - a)
      simp only [star_trivial, dotProduct_sub, sub_dotProduct, dotProduct_comm a (b A c n ᵥ* M)] at this
      linarith
    have t := turn (A := A) (c := c) n x M a
    rw [V_next, J]
    simp only [← ha]
    linarith

variable [Nonempty k]

/-- The least known way, and how little is known of it. -/
noncomputable def pick (P : Matrix k k ℝ) : ℝ × (k → ℝ) :=
  open Classical in if h : P.PosSemidef then (exists_least h).choose else 0

lemma pick_least (h : P.PosSemidef) : Least P (pick P).1 (pick P).2 := by
  rw [pick, dite_eq_left h]; exact (exists_least h).choose_spec

variable (A c) in
/-- **Do what is best by what is known, and lean a little the way least known.** -/
noncomputable def lean (ε : ℝ) : Way d k := fun n _ _ M P => b A c n ᵥ* M + ε • (pick P).2

omit [DecidableEq d] in
/-- What a lean teaches: all of the least known way, however small it is. -/
lemma lean_step {ε : ℝ} (hε : ε ≠ 0) {M : Matrix d k ℝ} (hP : P.PosSemidef) (hM : M * P = 0) (g : d → ℝ) :
    let a := g ᵥ* M + ε • (pick P).2
    left 0 P a = P - (pick P).1 • vecMulVec (pick P).2 (pick P).2
      ∧ told 0 P a ⬝ᵥ told 0 P a = (pick P).1
      ∧ ∀ z, (M + vecMulVec z (told 0 P a)) * left 0 P a = 0 := by
  intro a
  obtain ⟨one, way, -⟩ := pick_least hP
  have l0 := (pick_least hP).nonneg hP
  set l := (pick P).1
  set e := (pick P).2
  have ae : a = g ᵥ* M + ε • e := rfl
  have Pg : P *ᵥ (g ᵥ* M) = 0 := by
    rw [← BamdpLearntAnyway.sym hP, mulVec_transpose, vecMul_vecMul, hM, vecMul_zero]
  have Pa : P *ᵥ a = (ε * l) • e := by
    simp only [ae, mulVec_add, Pg, mulVec_smul, way, smul_smul, zero_add]
  have le : l * ((g ᵥ* M) ⬝ᵥ e) = 0 := by
    have := dot_sym hP (g ᵥ* M) e
    rwa [way, Pg, dotProduct_smul, dotProduct_zero, smul_eq_mul] at this
  have wd : width 0 P a = ε ^ 2 * l := by
    rw [width, Pa, dotProduct_smul, zero_add]
    simp only [ae, add_dotProduct, smul_dotProduct, one, smul_eq_mul]
    linear_combination ε * le
  have hl : left 0 P a = P - l • vecMulVec e e := by
    rw [left, wd, Pa, smul_vecMulVec, vecMulVec_smul, smul_smul, smul_smul]
    congr 2
    rcases eq_or_ne l 0 with q | q
    · simp [q]
    · field_simp
  have tt : told 0 P a ⬝ᵥ told 0 P a = l := by
    rw [told, Pa, smul_smul, smul_dotProduct, dotProduct_smul, one, wd]
    simp only [smul_eq_mul, mul_one]
    have w0 : 0 ≤ ε ^ 2 * l := by positivity
    rcases eq_or_ne l 0 with q | q
    · simp [q]
    · calc _ = (√(ε ^ 2 * l) * √(ε ^ 2 * l))⁻¹ * (ε * l) ^ 2 := by rw [mul_inv]; ring
        _ = l := by rw [Real.mul_self_sqrt w0]; field_simp
  refine ⟨hl, tt, fun z => ?_⟩
  have Me : l • (M *ᵥ e) = 0 := by rw [← mulVec_smul, ← way, mulVec_mulVec, hM, zero_mulVec]
  have eP : e ᵥ* (P - l • vecMulVec e e) = 0 := by
    rw [vecMul_sub, vecMul_smul, vecMul_vecMulVec, one, one_smul, ← mulVec_transpose, BamdpLearntAnyway.sym hP, way,
      sub_self]
  have MP : M * (P - l • vecMulVec e e) = 0 := by
    rw [Matrix.mul_sub, hM, Matrix.mul_smul, mul_vecMulVec, ← smul_vecMulVec, Me]; simp
  rw [hl, Matrix.add_mul, MP, told, Pa, smul_smul, vecMulVec_mul, smul_vecMul, eP]
  simp

/-- **Leaning by `ε` falls short of the best there is by just `n ε² / 2`.** So `V` cannot be bettered, and it is
reached as nearly as one likes with nothing told of what to try. -/
theorem nearly (h : Fresh μ) {ε : ℝ} (hε : ε ≠ 0) :
    ∀ (n : ℕ) (H : List (d → ℝ)) (x : d → ℝ) (M : Matrix d k ℝ) (P : Matrix k k ℝ), P.PosSemidef → M * P = 0 →
      Sound μ 0 A c (lean A c ε) n H x M P
        ∧ J μ 0 A c (lean A c ε) n H x M P = V A c n x M P - n * ε ^ 2 / 2 := by
  intro n
  induction n with
  | zero => intro H x M P _ _; simp [J, V, B, Sound]
  | succ n ih =>
    intro H x M P hP hM
    have := h.prob
    set a := b A c n ᵥ* M + ε • (pick P).2 with ha
    obtain ⟨l1, l2, l3⟩ := lean_step hε hP hM (b A c n)
    simp only [← ha] at l1 l2 l3
    have hL := left_psd le_rfl hP a
    have hi := fun z => ih (z :: H) (aim A n x M a + √(width 0 P a) • z) (M + vecMulVec z (told 0 P a)) _ hL (l3 z)
    have hq := V_step (A := A) (c := c) h n (aim A n x M a) (√(width 0 P a)) M (left 0 P a) (told 0 P a)
    have e := fun z => (hi z).2
    have la : lean A c ε n H x M P = a := rfl
    refine ⟨⟨?_, fun z => ?_⟩, ?_⟩
    · simp only [la, e]; exact hq.1.sub (integrable_const _)
    · simp only [la]; exact (hi z).1
    · rw [J]
      simp only [la, e]
      rw [integral_sub hq.1 (integrable_const _), hq.2, V_next, l2]
      have m : ∀ i, most (n - 1 - i) (left 0 P a) + (pick P).1 = most (n - 1 - i + 1) P := fun i => by
        rw [most_next hP (pick_least hP) (l1 ▸ hL), ← l1, add_comm]
      simp only [m]
      have t := turn (A := A) (c := c) n x M a
      have s : (b A c n ᵥ* M) ⬝ᵥ a - a ⬝ᵥ a / 2 = (b A c n ᵥ* M) ⬝ᵥ (b A c n ᵥ* M) / 2 - ε ^ 2 / 2 := by
        simp only [ha, dotProduct_add, add_dotProduct, dotProduct_smul, smul_dotProduct, (pick_least hP).one,
          smul_eq_mul, dotProduct_comm (pick P).2 (b A c n ᵥ* M)]
        ring
      simp only [integral_const, probReal_univ, one_smul]
      push_cast
      linarith

end BamdpExactBody

#print axioms BamdpExactBody.most_next
#print axioms BamdpExactBody.at_most
#print axioms BamdpExactBody.nearly
