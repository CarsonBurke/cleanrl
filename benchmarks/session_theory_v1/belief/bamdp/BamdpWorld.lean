import BamdpRate
import Mathlib.Probability.Process.Filtration
import Mathlib.MeasureTheory.Function.ConditionalExpectation.PullOut
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real

/-!
# The variance bonus in one fixed world, with a wrong prior, a lossy memory and a moving target

`BamdpRate` averages over a prior that is right, for finitely many behaviours, Gaussian noise and an exact memory. Here there is one
unknown world. The prior need not describe it. Noise only needs mean zero and variance at most `v` given the past. Pay may miss the
linear model by `ζ`. Behaviours need not be finitely many, and the maximiser may miss by `δ`, which counts only on average over the memories
it really meets. After each exact write the coverage (not the readout) may be replaced by a cheaper one, and the true weights may move.

The quantity that is tracked is the energy `(w - S)ᵀ P⁻¹ (w - S)`, how surprising the true world is to the memory. The exact KDA write
changes it by an identity (`Belief.bayes_step`). In that identity the misprediction appears with a minus sign, and noise adds at most
`log (1 + s / v)`, the same drop of `log det P` that pays for the variance. One telescoping sum therefore bounds three things:
how wrong the memory is, how wrong its predictions were along the way, and how much variance was probed.

Replacing the coverage by a larger one (`energy_anti`) never raises the energy. Its whole price is the volume `κ = log det` it hands back.
A drift `d` of the world is absorbed by adding any `D` to the coverage (`energy_add_le`), at the price `dᵀ D⁻¹ d` in energy.

All bounds are on averages over the noise. They grow with the prior's surprise at the true world, and are empty for a world far enough from it.
-/

open MeasureTheory ProbabilityTheory Matrix Finset

set_option linter.unusedSectionVars false

namespace Bamdp.OneWorld

open Bamdp.Gaussian

variable {k : Type*} [Fintype k] [DecidableEq k]

section Algebra

variable {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

lemma energy_nonneg (hP : P.PosDef) (μ w : k → ℝ) : 0 ≤ Belief.energy P μ w := by
  have h := hP.inv.posSemidef.dotProduct_mulVec_nonneg (w - μ)
  rwa [star_trivial] at h

/-- What a world pays can exceed what the memory predicts by at most a variance bonus plus the energy over `2 t`.
True in every world, for every feature vector: this is where the number of behaviours drops out. -/
lemma young (hP : P.PosDef) (μ w x : k → ℝ) {t : ℝ} (ht : 0 < t) :
    x ⬝ᵥ w ≤ x ⬝ᵥ μ + t / 2 * x ⬝ᵥ P *ᵥ x + Belief.energy P μ w / (2 * t) := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have c1 : P⁻¹ *ᵥ (P *ᵥ x) = x := by rw [mulVec_mulVec, nonsing_inv_mul _ hu, one_mulVec]
  have h := hP.inv.posSemidef.dotProduct_mulVec_nonneg ((w - μ) - t • P *ᵥ x)
  have c2 : (P *ᵥ x) ⬝ᵥ P⁻¹ *ᵥ (w - μ) = x ⬝ᵥ (w - μ) := by rw [symm_form hP.inv, c1, dotProduct_comm]
  have e : ((w - μ) - t • P *ᵥ x) ⬝ᵥ P⁻¹ *ᵥ ((w - μ) - t • P *ᵥ x) =
      Belief.energy P μ w - 2 * t * (x ⬝ᵥ w - x ⬝ᵥ μ) + t ^ 2 * x ⬝ᵥ P *ᵥ x := by
    unfold Belief.energy
    rw [mulVec_sub, mulVec_smul, c1, sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct,
      dotProduct_smul, dotProduct_smul, c2, dotProduct_comm (w - μ) x, dotProduct_comm (P *ᵥ x) x, dotProduct_sub]
    simp only [smul_eq_mul]; ring
  rw [star_trivial, e] at h
  have : 0 ≤ (Belief.energy P μ w - 2 * t * (x ⬝ᵥ w - x ⬝ᵥ μ) + t ^ 2 * x ⬝ᵥ P *ᵥ x) / (2 * t) := by positivity
  have e2 : (Belief.energy P μ w - 2 * t * (x ⬝ᵥ w - x ⬝ᵥ μ) + t ^ 2 * x ⬝ᵥ P *ᵥ x) / (2 * t) =
      Belief.energy P μ w / (2 * t) - (x ⬝ᵥ w - x ⬝ᵥ μ) + t / 2 * x ⬝ᵥ P *ᵥ x := by field_simp
  linarith

lemma gap_sq_le (hP : P.PosDef) (μ w x : k → ℝ) : (x ⬝ᵥ w - x ⬝ᵥ μ) ^ 2 ≤ x ⬝ᵥ P *ᵥ x * Belief.energy P μ w := by
  have h : ∀ t : ℝ, 0 ≤ x ⬝ᵥ P *ᵥ x * (t * t) + (-(2 * (x ⬝ᵥ w - x ⬝ᵥ μ))) * t + Belief.energy P μ w := fun t => by
    have hs : 0 ≤ x ⬝ᵥ P *ᵥ x := form_nonneg hP x
    have he := energy_nonneg hP μ w
    rcases le_or_gt t 0 with h0 | h0
    · rcases h0.eq_or_lt with rfl | h0
      · simpa using he
      have h1 := young hP μ w (-x) (neg_pos.2 h0)
      simp only [neg_dotProduct, mulVec_neg, dotProduct_neg, neg_neg] at h1
      have h2 : Belief.energy P μ w / (2 * -t) * (2 * -t) = Belief.energy P μ w := div_mul_cancel₀ _ (by linarith)
      nlinarith
    · have h1 := young hP μ w x h0
      have h2 : Belief.energy P μ w / (2 * t) * (2 * t) = Belief.energy P μ w := div_mul_cancel₀ _ (by positivity)
      nlinarith
  have := discrim_le_zero h
  unfold discrim at this; nlinarith

/-- The write as an account of surprise. `β` is how far mean pay is from linear, `u` how far it is from the prediction, `e` the noise. -/
lemma energy_step (hv : 0 < v) (hP : P.PosDef) (μ w : k → ℝ) (p e : ℝ) :
    Belief.energy (Belief.stepP v φ P) (μ + (p + e - φ ⬝ᵥ μ) • Belief.gain v P φ) w =
      Belief.energy P μ w + v⁻¹ * (p - φ ⬝ᵥ w) ^ 2 - (Belief.spread v P φ)⁻¹ * (p - φ ⬝ᵥ μ) ^ 2
        + (v⁻¹ - (Belief.spread v P φ)⁻¹) * e ^ 2
        + 2 * (v⁻¹ * (p - φ ⬝ᵥ w) - (Belief.spread v P φ)⁻¹ * (p - φ ⬝ᵥ μ)) * e := by
  have h := Belief.bayes_step (φ := φ) hv hP μ w (p + e)
  linear_combination -h

lemma noise_cost (hv : 0 < v) (hP : P.PosDef) :
    0 ≤ v⁻¹ - (Belief.spread v P φ)⁻¹ ∧ v⁻¹ - (Belief.spread v P φ)⁻¹ ≤ v⁻¹ ∧
      (v⁻¹ - (Belief.spread v P φ)⁻¹) * v ≤ Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) := by
  have hs := form_nonneg hP φ
  have hp := Belief.spread_pos (φ := φ) hv hP
  have hle : v ≤ Belief.spread v P φ := by unfold Belief.spread; linarith
  refine ⟨sub_nonneg.2 (inv_anti₀ hv hle), by linarith [inv_pos.2 hp], ?_⟩
  have h := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + φ ⬝ᵥ P *ᵥ φ / v by positivity)
  refine le_trans (le_of_eq ?_) h
  unfold Belief.spread at hp ⊢; field_simp

/-- Adding `D` to the coverage makes room for the world to move by `d`. -/
lemma energy_add_le {D : Matrix k k ℝ} (hP : P.PosDef) (hD : D.PosDef) (x d : k → ℝ) :
    (x + d) ⬝ᵥ (P + D)⁻¹ *ᵥ (x + d) ≤ x ⬝ᵥ P⁻¹ *ᵥ x + d ⬝ᵥ D⁻¹ *ᵥ d := by
  have hQ := hP.add hD
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hQ.isUnit
  set z := (P + D)⁻¹ *ᵥ (x + d) with hz
  have e : (P + D) *ᵥ z = x + d := by rw [hz, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  have h1 := young hP 0 x z one_pos
  have h2 := young hD 0 d z one_pos
  simp only [Belief.energy, sub_zero, dotProduct_zero, zero_add, mul_one] at h1 h2
  have h3 : z ⬝ᵥ (x + d) = z ⬝ᵥ P *ᵥ z + z ⬝ᵥ D *ᵥ z := by rw [← e, add_mulVec, dotProduct_add]
  have h4 : (x + d) ⬝ᵥ z = z ⬝ᵥ (x + d) := dotProduct_comm _ _
  rw [dotProduct_add] at h3
  rw [h4, dotProduct_add]; linarith

/-- A coverage that claims less than it could never makes the truth more surprising. -/
lemma energy_anti {Q : Matrix k k ℝ} (hP : P.PosDef) (hQ : Q.PosDef) (h : (Q - P).PosSemidef) (μ w : k → ℝ) :
    Belief.energy Q μ w ≤ Belief.energy P μ w := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hQ.isUnit
  set z := Q⁻¹ *ᵥ (w - μ) with hz
  have e : Q *ᵥ z = w - μ := by rw [hz, mulVec_mulVec, mul_nonsing_inv _ hu, one_mulVec]
  have h1 := young hP 0 (w - μ) z one_pos
  have h2 := h.dotProduct_mulVec_nonneg z
  rw [star_trivial, sub_mulVec, dotProduct_sub, e] at h2
  simp only [Belief.energy, sub_zero, dotProduct_zero, zero_add, mul_one] at h1
  have h4 : (w - μ) ⬝ᵥ z = z ⬝ᵥ (w - μ) := dotProduct_comm _ _
  change (w - μ) ⬝ᵥ z ≤ (w - μ) ⬝ᵥ P⁻¹ *ᵥ (w - μ)
  rw [h4]; linarith

lemma trace_inv_anti {Q : Matrix k k ℝ} (hP : P.PosDef) (hQ : Q.PosDef) (h : (Q - P).PosSemidef) : Q⁻¹.trace ≤ P⁻¹.trace :=
  sum_le_sum fun i _ => by simpa [Belief.energy] using energy_anti hP hQ h 0 (Pi.single i 1)

/-- Raising every variance by `r` hands back at most `r` times the total precision. -/
lemma log_det_add_le [Nonempty k] {r : ℝ} (hP : P.PosDef) (hr : 0 ≤ r) :
    Real.log (P + r • 1).det ≤ Real.log P.det + r * P⁻¹.trace := by
  have hu := (Matrix.isUnit_iff_isUnit_det _).mp hP.isUnit
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hM : (1 + r • P⁻¹).PosDef := Matrix.PosDef.one.add_posSemidef (hP.inv.posSemidef.smul hr)
  have e : P + r • 1 = P * (1 + r • P⁻¹) := by rw [Matrix.mul_add, Matrix.mul_one, Matrix.mul_smul, mul_nonsing_inv _ hu]
  have h := logdet_le_trace hM
  have ht : (1 + r • P⁻¹).trace = Fintype.card k + r * P⁻¹.trace := by simp [Matrix.trace_add, Matrix.trace_smul]
  have h2 := Real.log_le_sub_one_of_pos (div_pos hM.trace_pos hd)
  have h3 := mul_le_mul_of_nonneg_left h2 hd.le
  have h4 : (Fintype.card k : ℝ) * ((1 + r • P⁻¹).trace / Fintype.card k - 1) = r * P⁻¹.trace := by rw [ht]; field_simp; ring
  rw [e, det_mul, Real.log_mul hP.det_pos.ne' hM.det_pos.ne']; linarith

lemma posDef_of_ge {Q : Matrix k k ℝ} (hP : P.PosDef) (h : (Q - P).PosSemidef) : Q.PosDef := by
  simpa using hP.add_posSemidef h

end Algebra

variable {Ω : Type*} {mΩ : MeasurableSpace Ω}

/-- One life in one world. `φ n` are the features of the behaviour chosen in episode `n`, which may depend on anything seen before,
on private randomness and on circumstances. `pay n` is its mean pay given the past, `ε n` the rest, `w n` the true weights then.
The readout `S` is written by the exact KDA step from the coverage `P n` in use. The next coverage is free, subject to three prices:
the energy it may add (`τ`), the volume it may hand back (`κ`), and not claiming more precision than the exact write. -/
structure Life (k : Type*) [Fintype k] [DecidableEq k] (Pr : Measure Ω) (ℱ : Filtration ℕ mΩ) where
  v : ℝ
  v_pos : 0 < v
  P0 : Matrix k k ℝ
  S0 : k → ℝ
  w : ℕ → k → ℝ
  φ : ℕ → Ω → k → ℝ
  φ_meas : ∀ n, Measurable[ℱ n] (φ n)
  pay : ℕ → Ω → ℝ
  pay_meas : ∀ n, Measurable[ℱ n] (pay n)
  ζ : ℝ
  miss : ∀ n ω, |pay n ω - φ n ω ⬝ᵥ w n| ≤ ζ
  ε : ℕ → Ω → ℝ
  ε_meas : ∀ n, Measurable[ℱ (n + 1)] (ε n)
  ε_sq : ∀ n, Integrable (fun ω => ε n ω ^ 2) Pr
  ε_mean : ∀ n, Pr[ε n | ℱ n] =ᵐ[Pr] 0
  ε_var : ∀ n, Pr[fun ω => ε n ω ^ 2 | ℱ n] ≤ᵐ[Pr] fun _ => v
  P : ℕ → Ω → Matrix k k ℝ
  S : ℕ → Ω → k → ℝ
  P_meas : ∀ n, Measurable[ℱ n] (P n)
  S_meas : ∀ n, Measurable[ℱ n] (S n)
  P_zero : ∀ ω, P 0 ω = P0
  S_zero : ∀ ω, S 0 ω = S0
  pos : ∀ n ω, (P n ω).PosDef
  S_succ : ∀ n ω, S (n + 1) ω = S n ω + (pay n ω + ε n ω - φ n ω ⬝ᵥ S n ω) • Belief.gain v (P n ω) (φ n ω)
  τ : ℕ → ℝ
  κ : ℕ → ℝ
  τ_nonneg : ∀ n, 0 ≤ τ n
  κ_nonneg : ∀ n, 0 ≤ κ n
  keep_energy : ∀ n ω, Belief.energy (P (n + 1) ω) (S (n + 1) ω) (w (n + 1)) ≤
    Belief.energy (Belief.stepP v (φ n ω) (P n ω)) (S (n + 1) ω) (w n) + τ n
  keep_volume : ∀ n ω, Real.log (P (n + 1) ω).det ≤ Real.log (Belief.stepP v (φ n ω) (P n ω)).det + κ n
  keep_trace : ∀ n ω, (P (n + 1) ω)⁻¹.trace ≤ (Belief.stepP v (φ n ω) (P n ω))⁻¹.trace

namespace Life

variable {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ} (l : Life k Pr ℱ)

/-- Variance the memory assigns to the pay of the behaviour it is about to try. -/
noncomputable def s (n : ℕ) (ω : Ω) : ℝ := l.φ n ω ⬝ᵥ l.P n ω *ᵥ l.φ n ω
/-- How surprising the true world is to the memory. -/
noncomputable def energy (n : ℕ) (ω : Ω) : ℝ := Belief.energy (l.P n ω) (l.S n ω) (l.w n)
/-- Mean pay minus predicted pay. -/
noncomputable def u (n : ℕ) (ω : Ω) : ℝ := l.pay n ω - l.φ n ω ⬝ᵥ l.S n ω
noncomputable def sp (n : ℕ) (ω : Ω) : ℝ := Belief.spread l.v (l.P n ω) (l.φ n ω)

lemma meas (n : ℕ) : Measurable[ℱ n] (l.P n) ∧ Measurable[ℱ n] (l.S n) := ⟨l.P_meas n, l.S_meas n⟩
lemma P0_pos [Nonempty Ω] : l.P0.PosDef := l.P_zero (Classical.arbitrary Ω) ▸ l.pos 0 _

lemma meas_s (n : ℕ) : Measurable[ℱ n] (l.s n) := by
  let _ : MeasurableSpace Ω := ℱ n
  exact meas_dot (l.φ_meas n) (meas_mulVec (l.meas n).1 (l.φ_meas n))

lemma meas_sp (n : ℕ) : Measurable[ℱ n] (l.sp n) := by
  let _ : MeasurableSpace Ω := ℱ n
  exact meas_spread l.v (l.meas n).1 (l.φ_meas n)

lemma meas_u (n : ℕ) : Measurable[ℱ n] (l.u n) := by
  let _ : MeasurableSpace Ω := ℱ n
  exact (l.pay_meas n).sub (meas_dot (l.φ_meas n) (l.meas n).2)

lemma meas_miss (n : ℕ) : Measurable[ℱ n] fun ω => l.pay n ω - l.φ n ω ⬝ᵥ l.w n := by
  let _ : MeasurableSpace Ω := ℱ n
  exact (l.pay_meas n).sub (meas_dot (l.φ_meas n) measurable_const)

lemma meas_energy (n : ℕ) : Measurable[ℱ n] (l.energy n) := by
  let _ : MeasurableSpace Ω := ℱ n
  have h : Measurable fun ω => l.w n - l.S n ω := measurable_const.sub (l.meas n).2
  exact meas_dot h (meas_mulVec (meas_inv (l.meas n).1) h)

lemma s_nonneg (n : ℕ) (ω : Ω) : 0 ≤ l.s n ω := form_nonneg (l.pos n ω) _
lemma e_nonneg (n : ℕ) (ω : Ω) : 0 ≤ l.energy n ω := energy_nonneg (l.pos n ω) _ _
lemma sp_pos (n : ℕ) (ω : Ω) : 0 < l.sp n ω := Belief.spread_pos l.v_pos (l.pos n ω)
lemma ζ_nonneg [Nonempty Ω] : 0 ≤ l.ζ := (abs_nonneg _).trans (l.miss 0 (Classical.arbitrary Ω))

/-- Total information bought by episode `n`, in nats times two. -/
noncomputable def info (n : ℕ) (ω : Ω) : ℝ := ∑ i ∈ range n, Real.log (1 + l.s i ω / l.v)

/-- All the information `n` episodes can buy: the room the prior leaves, and the volume the lossy coverage handed back. -/
noncomputable def cap (L : ℝ) (n : ℕ) : ℝ := room l.v L n l.P0 + ∑ i ∈ range n, l.κ i

lemma info_le [Nonempty k] {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (n : ℕ) (ω : Ω) :
    l.info n ω ≤ l.cap L n := by
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hv := l.v_pos
  have h : ∀ n j, l.info n ω + room l.v L j (l.P n ω) ≤ room l.v L (j + n) l.P0 + ∑ i ∈ range n, l.κ i := by
    intro n
    induction n with
    | zero => intro j; simp [info, l.P_zero]
    | succ n ih =>
      intro j
      have h1 := room_step (φ := l.φ n ω) l.v_pos (hL n ω) (l.pos n ω) j
      have h2 := ih (j + 1)
      have h3 : room l.v L j (l.P (n + 1) ω) ≤ room l.v L j (Belief.stepP l.v (l.φ n ω) (l.P n ω)) + l.κ n := by
        have ht := trace_inv_pos (l.pos (n + 1) ω)
        have h4 : Real.log (((l.P (n + 1) ω)⁻¹.trace + j * (L / l.v)) / Fintype.card k) ≤
            Real.log (((Belief.stepP l.v (l.φ n ω) (l.P n ω))⁻¹.trace + j * (L / l.v)) / Fintype.card k) :=
          Real.log_le_log (by positivity) (div_le_div_of_nonneg_right (by linarith [l.keep_trace n ω]) hd.le)
        have := mul_le_mul_of_nonneg_left h4 hd.le
        have := l.keep_volume n ω
        unfold room; linarith
      have e : l.info (n + 1) ω = l.info n ω + Real.log (1 + l.s n ω / l.v) := sum_range_succ _ _
      rw [e, sum_range_succ, show j + (n + 1) = j + 1 + n by ring]
      change _ + Real.log (1 + l.s n ω / l.v) ≤ _ at h1
      linarith
  have h1 := h n 0
  have h2 := room_nonneg l.v_pos hL0 (l.pos n ω) 0
  rw [zero_add] at h1; unfold cap; linarith

/-- The account of surprise, along the life. -/
lemma energy_succ (n : ℕ) (ω : Ω) : l.energy (n + 1) ω ≤
    l.energy n ω + l.v⁻¹ * (l.pay n ω - l.φ n ω ⬝ᵥ l.w n) ^ 2 - (l.sp n ω)⁻¹ * l.u n ω ^ 2
      + (l.v⁻¹ - (l.sp n ω)⁻¹) * l.ε n ω ^ 2
      + 2 * (l.v⁻¹ * (l.pay n ω - l.φ n ω ⬝ᵥ l.w n) - (l.sp n ω)⁻¹ * l.u n ω) * l.ε n ω + l.τ n := by
  have h := energy_step (φ := l.φ n ω) l.v_pos (l.pos n ω) (l.S n ω) (l.w n) (l.pay n ω) (l.ε n ω)
  have h2 := l.keep_energy n ω
  rw [← l.S_succ n ω] at h
  rw [h] at h2; exact h2

lemma energy_succ_le (n : ℕ) (ω : Ω) :
    l.energy (n + 1) ω ≤ l.energy n ω + l.v⁻¹ * (2 * l.ζ ^ 2 + 2 * l.ε n ω ^ 2) + l.τ n := by
  have h := Belief.bayes_step (φ := l.φ n ω) l.v_pos (l.pos n ω) (l.S n ω) (l.w n) (l.pay n ω + l.ε n ω)
  have h1 : 0 ≤ (Belief.spread l.v (l.P n ω) (l.φ n ω))⁻¹ * (l.pay n ω + l.ε n ω - l.φ n ω ⬝ᵥ l.S n ω) ^ 2 :=
    mul_nonneg (inv_nonneg.2 (l.sp_pos n ω).le) (sq_nonneg _)
  have h2 : (l.pay n ω + l.ε n ω - l.φ n ω ⬝ᵥ l.w n) ^ 2 ≤ 2 * l.ζ ^ 2 + 2 * l.ε n ω ^ 2 := by
    have := sq_le_sq' (abs_le.1 (l.miss n ω)).1 (abs_le.1 (l.miss n ω)).2
    nlinarith [sq_nonneg (l.pay n ω - l.φ n ω ⬝ᵥ l.w n - l.ε n ω)]
  have h3 := mul_le_mul_of_nonneg_left h2 (inv_nonneg.2 l.v_pos.le)
  have h4 := l.keep_energy n ω
  rw [← l.S_succ n ω] at h
  change Belief.energy _ _ _ ≤ Belief.energy _ _ _ + _ + _
  linarith

lemma energy_int (n : ℕ) : Integrable (l.energy n) Pr := by
  induction n with
  | zero =>
    refine (integrable_const (μ := Pr) (Belief.energy l.P0 l.S0 (l.w 0))).congr (Filter.Eventually.of_forall fun ω => ?_)
    simp only [energy, l.P_zero, l.S_zero]
  | succ n ih =>
    refine ((ih.add (((integrable_const (2 * l.ζ ^ 2)).add ((l.ε_sq n).const_mul 2)).const_mul l.v⁻¹)).add
      (integrable_const (l.τ n))).mono' ((l.meas_energy (n + 1)).mono (ℱ.le _) le_rfl).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (l.e_nonneg _ _)]
    exact l.energy_succ_le n ω

variable {b : ℝ}

lemma u_sq_le (hb : ∀ n ω, l.s n ω ≤ b) (n : ℕ) (ω : Ω) :
    l.u n ω ^ 2 ≤ 2 * l.ζ ^ 2 + 2 * (b * l.energy n ω) := by
  have h1 := gap_sq_le (l.pos n ω) (l.S n ω) (l.w n) (l.φ n ω)
  have h2 := mul_le_mul_of_nonneg_right (hb n ω) (l.e_nonneg n ω)
  have h3 := sq_le_sq' (abs_le.1 (l.miss n ω)).1 (abs_le.1 (l.miss n ω)).2
  unfold u
  change _ ≤ l.s n ω * l.energy n ω at h1
  nlinarith [sq_nonneg ((l.pay n ω - l.φ n ω ⬝ᵥ l.w n) - (l.φ n ω ⬝ᵥ l.w n - l.φ n ω ⬝ᵥ l.S n ω))]

lemma u_sq_int (hb : ∀ n ω, l.s n ω ≤ b) (n : ℕ) : Integrable (fun ω => l.u n ω ^ 2) Pr := by
  refine ((integrable_const (2 * l.ζ ^ 2)).add (((l.energy_int n).const_mul b).const_mul 2)).mono'
    (((l.meas_u n).mono (ℱ.le _) le_rfl).pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_of_nonneg (sq_nonneg _)]; exact l.u_sq_le hb n ω

lemma inv_sp_le (n : ℕ) (ω : Ω) : (l.sp n ω)⁻¹ ≤ l.v⁻¹ := sub_nonneg.1 (noise_cost (φ := l.φ n ω) l.v_pos (l.pos n ω)).1

lemma ε_int (n : ℕ) : MemLp (l.ε n) 2 Pr :=
  (memLp_two_iff_integrable_sq ((l.ε_meas n).mono (ℱ.le _) le_rfl).aestronglyMeasurable).2 (l.ε_sq n)

lemma info_int [Nonempty k] {L : ℝ} (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (n : ℕ) :
    Integrable (l.info n) Pr := by
  have h0 : ∀ ω, 0 ≤ l.info n ω := fun ω => sum_nonneg fun i _ =>
    Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (l.s_nonneg i ω) l.v_pos.le))
  refine (integrable_const (l.cap L n)).mono' (Measurable.aestronglyMeasurable ?_) (Filter.Eventually.of_forall fun ω => ?_)
  · exact Finset.measurable_sum _ fun i _ => (((l.meas_s i).mono (ℱ.le _) le_rfl).div_const _ |>.const_add 1).log
  · rw [Real.norm_of_nonneg (h0 ω)]; exact l.info_le hL0 hL n ω

/-- One write, on average: surprise rises by at most the information bought plus the model's miss, and falls by the misprediction. -/
lemma mean_energy_succ (hb : ∀ n ω, l.s n ω ≤ b) (n : ℕ)
    (hi : Integrable (fun ω => Real.log (1 + l.s n ω / l.v)) Pr) :
    ∫ ω, l.energy (n + 1) ω ∂Pr + ∫ ω, (l.sp n ω)⁻¹ * l.u n ω ^ 2 ∂Pr ≤
      ∫ ω, l.energy n ω ∂Pr + ∫ ω, Real.log (1 + l.s n ω / l.v) ∂Pr + l.ζ ^ 2 / l.v + l.τ n := by
  have hv := l.v_pos
  have msp : Measurable[ℱ n] fun ω => (l.sp n ω)⁻¹ := (l.meas_sp n).inv
  have msp' := msp.mono (ℱ.le n) le_rfl
  have hsp0 : ∀ ω, 0 ≤ (l.sp n ω)⁻¹ := fun ω => inv_nonneg.2 (l.sp_pos n ω).le
  -- the noise square
  set c : Ω → ℝ := fun ω => l.v⁻¹ - (l.sp n ω)⁻¹ with hc
  have mc : StronglyMeasurable[ℱ n] c := (msp.const_sub _).stronglyMeasurable
  have nc : ∀ ω, 0 ≤ c ω ∧ c ω ≤ l.v⁻¹ ∧ c ω * l.v ≤ Real.log (1 + l.s n ω / l.v) :=
    fun ω => noise_cost (φ := l.φ n ω) l.v_pos (l.pos n ω)
  have ic : Integrable (fun ω => c ω * l.ε n ω ^ 2) Pr := by
    refine ((l.ε_sq n).const_mul l.v⁻¹).mono' ((mc.mono (ℱ.le n)).aestronglyMeasurable.mul (l.ε_sq n).1)
      (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg (nc ω).1 (sq_nonneg _))]
    exact mul_le_mul_of_nonneg_right (nc ω).2.1 (sq_nonneg _)
  have h1 : ∫ ω, c ω * l.ε n ω ^ 2 ∂Pr ≤ ∫ ω, Real.log (1 + l.s n ω / l.v) ∂Pr := by
    rw [← integral_condExp (ℱ.le n)]
    refine integral_mono_ae integrable_condExp hi ?_
    have h := condExp_mul_of_stronglyMeasurable_left mc ic (l.ε_sq n)
    filter_upwards [h, l.ε_var n] with ω h1 h2
    change (Pr[c * fun ω => l.ε n ω ^ 2 | ℱ n]) ω ≤ _
    rw [h1]
    exact (mul_le_mul_of_nonneg_left h2 (nc ω).1).trans (nc ω).2.2
  -- the cross term
  set a : Ω → ℝ := fun ω => 2 * (l.v⁻¹ * (l.pay n ω - l.φ n ω ⬝ᵥ l.w n) - (l.sp n ω)⁻¹ * l.u n ω) with ha
  have ma : StronglyMeasurable[ℱ n] a :=
    ((((l.meas_miss n).const_mul _).sub (msp.mul (l.meas_u n))).const_mul 2).stronglyMeasurable
  have la : MemLp a 2 Pr := by
    refine (memLp_two_iff_integrable_sq (ma.mono (ℱ.le n)).aestronglyMeasurable).2 ?_
    refine ((integrable_const (8 * l.v⁻¹ ^ 2 * l.ζ ^ 2)).add ((l.u_sq_int hb n).const_mul (8 * l.v⁻¹ ^ 2))).mono'
      ((ma.mono (ℱ.le n)).measurable.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (sq_nonneg _)]
    have h3 := sq_le_sq' (abs_le.1 (l.miss n ω)).1 (abs_le.1 (l.miss n ω)).2
    have h4 : (l.sp n ω)⁻¹ ^ 2 ≤ l.v⁻¹ ^ 2 := pow_le_pow_left₀ (hsp0 ω) (l.inv_sp_le n ω) 2
    have h5 := mul_le_mul_of_nonneg_right h4 (sq_nonneg (l.u n ω))
    have h6 := mul_le_mul_of_nonneg_left h3 (sq_nonneg l.v⁻¹)
    simp only [ha, Pi.add_apply]
    nlinarith [sq_nonneg (l.v⁻¹ * (l.pay n ω - l.φ n ω ⬝ᵥ l.w n) + (l.sp n ω)⁻¹ * l.u n ω)]
  have ia : Integrable (fun ω => a ω * l.ε n ω) Pr := la.integrable_mul (l.ε_int n)
  have h2 : ∫ ω, a ω * l.ε n ω ∂Pr = 0 := by
    rw [← integral_condExp (ℱ.le n)]
    have h := condExp_mul_of_stronglyMeasurable_left ma ia ((l.ε_int n).integrable one_le_two)
    refine (integral_congr_ae ?_).trans (integral_zero _ _)
    filter_upwards [h, l.ε_mean n] with ω h1 h2
    change (Pr[a * l.ε n | ℱ n]) ω = _
    rw [h1, Pi.mul_apply, h2]; simp
  -- the misprediction and the miss
  have iu : Integrable (fun ω => (l.sp n ω)⁻¹ * l.u n ω ^ 2) Pr := by
    refine ((l.u_sq_int hb n).const_mul l.v⁻¹).mono' (msp'.aestronglyMeasurable.mul (l.u_sq_int hb n).1)
      (Filter.Eventually.of_forall fun ω => ?_)
    rw [Real.norm_of_nonneg (mul_nonneg (hsp0 ω) (sq_nonneg _))]
    exact mul_le_mul_of_nonneg_right (l.inv_sp_le n ω) (sq_nonneg _)
  have key : ∀ ω, l.energy (n + 1) ω + (l.sp n ω)⁻¹ * l.u n ω ^ 2 ≤
      l.energy n ω + (l.ζ ^ 2 / l.v + l.τ n) + c ω * l.ε n ω ^ 2 + a ω * l.ε n ω := fun ω => by
    have h3 := mul_le_mul_of_nonneg_left (sq_le_sq' (abs_le.1 (l.miss n ω)).1 (abs_le.1 (l.miss n ω)).2) (inv_nonneg.2 hv.le)
    have h4 := l.energy_succ n ω
    rw [div_eq_inv_mul]; simp only [hc, ha]; linarith
  have i1 : Integrable (fun ω => l.energy n ω + (l.ζ ^ 2 / l.v + l.τ n)) Pr := (l.energy_int n).add (integrable_const _)
  have i2 : Integrable (fun ω => l.energy n ω + (l.ζ ^ 2 / l.v + l.τ n) + c ω * l.ε n ω ^ 2) Pr := i1.add ic
  calc _ = ∫ ω, (l.energy (n + 1) ω + (l.sp n ω)⁻¹ * l.u n ω ^ 2) ∂Pr := (integral_add (l.energy_int _) iu).symm
    _ ≤ ∫ ω, (l.energy n ω + (l.ζ ^ 2 / l.v + l.τ n) + c ω * l.ε n ω ^ 2 + a ω * l.ε n ω) ∂Pr :=
        integral_mono ((l.energy_int _).add iu) (i2.add ia) key
    _ = ∫ ω, l.energy n ω ∂Pr + (l.ζ ^ 2 / l.v + l.τ n) + ∫ ω, c ω * l.ε n ω ^ 2 ∂Pr + ∫ ω, a ω * l.ε n ω ∂Pr := by
        rw [integral_add i2 ia, integral_add i1 ic, integral_add (l.energy_int n) (integrable_const _), integral_const, probReal_univ,
          one_smul]
    _ ≤ _ := by rw [h2]; linarith

/-! ### The whole life -/

variable [Nonempty k] {L : ℝ}

lemma log_nonneg (n : ℕ) (ω : Ω) : 0 ≤ Real.log (1 + l.s n ω / l.v) :=
  Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (l.s_nonneg n ω) l.v_pos.le))

lemma log_int (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (n : ℕ) :
    Integrable (fun ω => Real.log (1 + l.s n ω / l.v)) Pr := by
  refine ((l.info_int hL0 hL (n + 1)).sub (l.info_int hL0 hL n)).congr (Filter.Eventually.of_forall fun ω => ?_)
  change l.info (n + 1) ω - l.info n ω = _
  rw [info, sum_range_succ, info]; ring

/-- All the surprise a life of `N` episodes can hold: what the prior starts with, what noise can add and compression
handed back (`cap`), what the miss adds, what drift adds. -/
noncomputable def budget (L : ℝ) (N : ℕ) : ℝ :=
  Belief.energy l.P0 l.S0 (l.w 0) + l.cap L N + N * (l.ζ ^ 2 / l.v) + ∑ i ∈ range N, l.τ i

/-- **Every rule.** However behaviours are chosen, the memory stays within the budget of the true world, and so do all the squared
mispredictions it makes on the way. -/
theorem surprise (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (hb : ∀ n ω, l.s n ω ≤ b) (n : ℕ) :
    ∫ ω, l.energy n ω ∂Pr + ∑ i ∈ range n, ∫ ω, (l.sp i ω)⁻¹ * l.u i ω ^ 2 ∂Pr ≤ l.budget L n := by
  have h : ∫ ω, l.energy n ω ∂Pr + ∑ i ∈ range n, ∫ ω, (l.sp i ω)⁻¹ * l.u i ω ^ 2 ∂Pr ≤
      Belief.energy l.P0 l.S0 (l.w 0) + ∑ i ∈ range n, ∫ ω, Real.log (1 + l.s i ω / l.v) ∂Pr + n * (l.ζ ^ 2 / l.v)
        + ∑ i ∈ range n, l.τ i := by
    induction n with
    | zero => simp [energy, l.P_zero, l.S_zero]
    | succ n ih =>
      have := l.mean_energy_succ hb n (l.log_int hL0 hL n)
      rw [sum_range_succ, sum_range_succ, sum_range_succ]; push_cast; linarith
  have h2 : ∑ i ∈ range n, ∫ ω, Real.log (1 + l.s i ω / l.v) ∂Pr ≤ l.cap L n := by
    rw [← integral_finsetSum _ fun i _ => l.log_int hL0 hL i]
    refine (integral_mono (l.info_int hL0 hL n) (integrable_const (l.cap L n)) (l.info_le hL0 hL n)).trans_eq ?_
    simp
  unfold budget; linarith

lemma log_sum_le (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (n : ℕ) :
    ∑ i ∈ range n, ∫ ω, Real.log (1 + l.s i ω / l.v) ∂Pr ≤ l.cap L n := by
  rw [← integral_finsetSum _ fun i _ => l.log_int hL0 hL i]
  refine (integral_mono (l.info_int hL0 hL n) (integrable_const (l.cap L n)) (l.info_le hL0 hL n)).trans_eq ?_
  simp

lemma cap_mono (hL0 : 0 ≤ L) {n N : ℕ} (h : n ≤ N) : l.cap L n ≤ l.cap L N := by
  have := Pr.nonempty_of_neZero
  have ht := trace_inv_pos l.P0_pos
  have hd : (0 : ℝ) < Fintype.card k := Nat.cast_pos.2 Fintype.card_pos
  have hv := l.v_pos
  have hr : 0 ≤ L / l.v := by positivity
  have h1 : room l.v L n l.P0 ≤ room l.v L N l.P0 := by unfold room; gcongr
  have h2 : ∑ i ∈ range n, l.κ i ≤ ∑ i ∈ range N, l.κ i :=
    sum_le_sum_of_subset_of_nonneg (range_subset_range.2 h) fun i _ _ => l.κ_nonneg i
  unfold cap; linarith

lemma budget_mono (hL0 : 0 ≤ L) {n N : ℕ} (h : n ≤ N) : l.budget L n ≤ l.budget L N := by
  have hr := l.cap_mono hL0 h
  have h2 : (n : ℝ) * (l.ζ ^ 2 / l.v) ≤ N * (l.ζ ^ 2 / l.v) :=
    mul_le_mul_of_nonneg_right (Nat.cast_le.2 h) (div_nonneg (sq_nonneg _) l.v_pos.le)
  have h3 : ∑ i ∈ range n, l.τ i ≤ ∑ i ∈ range N, l.τ i :=
    sum_le_sum_of_subset_of_nonneg (range_subset_range.2 h) fun i _ _ => l.τ_nonneg i
  unfold budget; linarith

lemma energy_mean_le (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (hb : ∀ n ω, l.s n ω ≤ b) (n : ℕ) :
    ∫ ω, l.energy n ω ∂Pr ≤ l.budget L n := by
  have h := l.surprise hL0 hL hb n
  have h2 : 0 ≤ ∑ i ∈ range n, ∫ ω, (l.sp i ω)⁻¹ * l.u i ω ^ 2 ∂Pr := sum_nonneg fun i _ => integral_nonneg fun ω =>
    mul_nonneg (inv_nonneg.2 (l.sp_pos i ω).le) (sq_nonneg _)
  linarith

/-- **Every rule.** The squared errors of the memory's predictions, made before each episode, add up to at most `(v + b)` budgets. -/
theorem prediction (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (hb : ∀ n ω, l.s n ω ≤ b)
    (hb0 : 0 ≤ b) (N : ℕ) : ∑ i ∈ range N, ∫ ω, l.u i ω ^ 2 ∂Pr ≤ (l.v + b) * l.budget L N := by
  have hv := l.v_pos
  have h := l.surprise hL0 hL hb N
  have h0 : 0 ≤ ∫ ω, l.energy N ω ∂Pr := integral_nonneg fun ω => l.e_nonneg N ω
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (show ∑ i ∈ range N, ∫ ω, (l.sp i ω)⁻¹ * l.u i ω ^ 2 ∂Pr ≤ _ by linarith)
    (by linarith : 0 ≤ l.v + b))
  rw [mul_sum]
  refine sum_le_sum fun i _ => ?_
  rw [← integral_const_mul]
  have hp : ∀ ω, l.u i ω ^ 2 ≤ (l.v + b) * ((l.sp i ω)⁻¹ * l.u i ω ^ 2) := fun ω => by
    have h1 : l.sp i ω ≤ l.v + b := by
      have := hb i ω
      unfold sp Belief.spread; unfold s at this; linarith
    have h2 : 1 ≤ (l.v + b) * (l.sp i ω)⁻¹ := by
      rw [← div_eq_mul_inv, le_div_iff₀ (l.sp_pos i ω)]; linarith
    nlinarith [sq_nonneg (l.u i ω)]
  refine integral_mono (l.u_sq_int hb i) (Integrable.const_mul ?_ _) hp
  refine ((l.u_sq_int hb i).const_mul l.v⁻¹).mono'
    (((l.meas_sp i).inv.mono (ℱ.le i) le_rfl).aestronglyMeasurable.mul (l.u_sq_int hb i).1) (Filter.Eventually.of_forall fun ω => ?_)
  rw [Real.norm_of_nonneg (mul_nonneg (inv_nonneg.2 (l.sp_pos i ω).le) (sq_nonneg _))]
  exact mul_le_mul_of_nonneg_right (l.inv_sp_le i ω) (sq_nonneg _)

/-- **Loss in one fixed world.** `C n` is what some rival behaviour open in episode `n` would pay on average; its features `ψ` may be anything.
The agent picks features whose predicted pay plus `t / 2` times variance is within `δ n` of every open behaviour's; `δ` may
depend on the memory, and only its average along the agent's own life counts. Over `N` episodes it earns at most this much less than the
rivals. The world and the prior enter through `budget`, the number of behaviours does not enter. -/
theorem loss (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (hb : ∀ n ω, l.s n ω ≤ b) (hb0 : 0 ≤ b)
    {t : ℝ} (ht : 0 < t) {C δ : ℕ → Ω → ℝ} (hC : ∀ n, Integrable (C n) Pr) (hδ : ∀ n, Integrable (δ n) Pr)
    (hi : ∀ n ω, ∃ ψ : k → ℝ, C n ω ≤ ψ ⬝ᵥ l.w n + l.ζ ∧
      ψ ⬝ᵥ l.S n ω + t / 2 * ψ ⬝ᵥ l.P n ω *ᵥ ψ ≤ l.φ n ω ⬝ᵥ l.S n ω + t / 2 * l.s n ω + δ n ω) (N : ℕ) :
    ∑ n ∈ range N, ∫ ω, (C n ω - l.pay n ω) ∂Pr ≤
      N * l.ζ + ∑ n ∈ range N, ∫ ω, δ n ω ∂Pr + N * l.budget L N / (2 * t) + t / 2 * (l.v + b) * l.cap L N + √(N * ((l.v + b) * l.budget L N)) := by
  have hv := l.v_pos
  have hG0 : 0 ≤ l.budget L N := (integral_nonneg fun ω => l.e_nonneg N ω).trans (l.energy_mean_le hL0 hL hb N)
  have iu : ∀ n, Integrable (l.u n) Pr := fun n =>
    ((memLp_two_iff_integrable_sq ((l.meas_u n).mono (ℱ.le _) le_rfl).aestronglyMeasurable).2 (l.u_sq_int hb n)).integrable one_le_two
  have iφ : ∀ n, Integrable (fun ω => (l.v + b) * Real.log (1 + l.s n ω / l.v)) Pr := fun n => (l.log_int hL0 hL n).const_mul _
  have ipay : ∀ n, Integrable (l.pay n) Pr := fun n => by
    refine (integrable_const (L * (l.w n ⬝ᵥ l.w n) + 1 + l.ζ)).mono' ((l.pay_meas n).mono (ℱ.le _) le_rfl).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    have h1 := abs_le.1 (l.miss n ω)
    have h2 : (l.φ n ω ⬝ᵥ l.w n) ^ 2 ≤ L * (l.w n ⬝ᵥ l.w n) := by
      have h := Finset.sum_mul_sq_le_sq_mul_sq univ (l.φ n ω) (l.w n)
      have e : ∀ x : k → ℝ, ∑ i, x i ^ 2 = x ⬝ᵥ x := fun x => sum_congr rfl fun i _ => sq (x i)
      rw [e, e] at h
      exact h.trans (mul_le_mul_of_nonneg_right (hL n ω) (by simpa using dotProduct_star_self_nonneg (l.w n)))
    have h3 : |l.φ n ω ⬝ᵥ l.w n| ≤ L * (l.w n ⬝ᵥ l.w n) + 1 := by
      rw [← sq_abs] at h2; nlinarith [sq_nonneg (|l.φ n ω ⬝ᵥ l.w n| - 1), abs_nonneg (l.φ n ω ⬝ᵥ l.w n)]
    have h4 := abs_le.1 h3
    rw [Real.norm_eq_abs, abs_le]; constructor <;> linarith
  -- one episode
  have one : ∀ n ω, C n ω - l.pay n ω ≤
      l.ζ + δ n ω + (2 * t)⁻¹ * l.energy n ω + t / 2 * ((l.v + b) * Real.log (1 + l.s n ω / l.v)) + |l.u n ω| := fun n ω => by
    obtain ⟨ψ, h1, h2⟩ := hi n ω
    have h3 := young (l.pos n ω) (l.S n ω) (l.w n) ψ ht
    have h4 := var_le_log hv (l.s_nonneg n ω) (hb n ω)
    have h5 := mul_le_mul_of_nonneg_left h4 (half_pos ht).le
    have h6 := neg_abs_le (l.u n ω)
    have e : l.u n ω = l.pay n ω - l.φ n ω ⬝ᵥ l.S n ω := rfl
    change _ ≤ _ + l.energy n ω / (2 * t) at h3
    rw [div_eq_inv_mul (l.energy n ω)] at h3
    linarith
  have step : ∀ n ∈ range N, ∫ ω, (C n ω - l.pay n ω) ∂Pr ≤ l.ζ + (2 * t)⁻¹ * l.budget L N + ∫ ω, δ n ω ∂Pr
      + t / 2 * (l.v + b) * ∫ ω, Real.log (1 + l.s n ω / l.v) ∂Pr + ∫ ω, |l.u n ω| ∂Pr := fun n hn => by
    have i00 : Integrable (fun ω => l.ζ + δ n ω) Pr := (integrable_const _).add (hδ n)
    have i0 : Integrable (fun ω => l.ζ + δ n ω + (2 * t)⁻¹ * l.energy n ω) Pr :=
      i00.add ((l.energy_int n).const_mul _)
    have i1 : Integrable (fun ω => l.ζ + δ n ω + (2 * t)⁻¹ * l.energy n ω + t / 2 * ((l.v + b) * Real.log (1 + l.s n ω / l.v))) Pr :=
      i0.add ((iφ n).const_mul _)
    refine (integral_mono ((hC n).sub (ipay n)) (i1.add (iu n).abs) (one n)).trans ?_
    have h := (l.energy_mean_le hL0 hL hb n).trans (l.budget_mono hL0 (mem_range.1 hn).le)
    have h' := mul_le_mul_of_nonneg_left h (show 0 ≤ (2 * t)⁻¹ by positivity)
    have e : ∫ ω, (l.ζ + δ n ω + (2 * t)⁻¹ * l.energy n ω + t / 2 * ((l.v + b) * Real.log (1 + l.s n ω / l.v)) + |l.u n ω|) ∂Pr =
        l.ζ + ∫ ω, δ n ω ∂Pr + (2 * t)⁻¹ * ∫ ω, l.energy n ω ∂Pr + t / 2 * ((l.v + b) * ∫ ω, Real.log (1 + l.s n ω / l.v) ∂Pr)
          + ∫ ω, |l.u n ω| ∂Pr := by
      rw [integral_add i1 (iu n).abs, integral_add i0 ((iφ n).const_mul _),
        integral_add i00 ((l.energy_int n).const_mul _), integral_add (integrable_const _) (hδ n)]
      simp only [integral_const_mul, integral_const, probReal_univ, one_smul]
    change ∫ ω, (l.ζ + δ n ω + (2 * t)⁻¹ * l.energy n ω + t / 2 * ((l.v + b) * Real.log (1 + l.s n ω / l.v)) + |l.u n ω|) ∂Pr ≤ _
    rw [e]; linarith
  -- mispredictions, by Cauchy-Schwarz over episodes and chance
  have hu : ∑ n ∈ range N, ∫ ω, |l.u n ω| ∂Pr ≤ √(N * ((l.v + b) * l.budget L N)) := by
    refine Real.le_sqrt_of_sq_le ?_
    have h1 : ∀ n, (∫ ω, |l.u n ω| ∂Pr) ^ 2 ≤ ∫ ω, l.u n ω ^ 2 ∂Pr := fun n => by
      set M := ∫ ω, |l.u n ω| ∂Pr with hM
      have h2 : 0 ≤ ∫ ω, (|l.u n ω| - M) ^ 2 ∂Pr := integral_nonneg fun ω => sq_nonneg _
      have e : ∀ ω, (|l.u n ω| - M) ^ 2 = l.u n ω ^ 2 - 2 * M * |l.u n ω| + M ^ 2 := fun ω => by rw [sub_sq, sq_abs]; ring
      have i3 : Integrable (fun ω => 2 * M * |l.u n ω|) Pr := (iu n).abs.const_mul _
      have i4 : Integrable (fun ω => l.u n ω ^ 2 - 2 * M * |l.u n ω|) Pr := (l.u_sq_int hb n).sub i3
      simp only [e] at h2
      rw [integral_add i4 (integrable_const _), integral_sub (l.u_sq_int hb n) i3, integral_const_mul, ← hM, integral_const,
        probReal_univ, one_smul] at h2
      nlinarith
    calc (∑ n ∈ range N, ∫ ω, |l.u n ω| ∂Pr) ^ 2 ≤ N * ∑ n ∈ range N, (∫ ω, |l.u n ω| ∂Pr) ^ 2 := by
          simpa using Finset.sum_mul_sq_le_sq_mul_sq (range N) (fun _ => (1 : ℝ)) (fun n => ∫ ω, |l.u n ω| ∂Pr)
      _ ≤ N * ∑ n ∈ range N, ∫ ω, l.u n ω ^ 2 ∂Pr := by gcongr with n _; exact h1 n
      _ ≤ _ := mul_le_mul_of_nonneg_left (l.prediction hL0 hL hb hb0 N) (Nat.cast_nonneg N)
  refine (sum_le_sum step).trans ?_
  rw [sum_add_distrib, sum_add_distrib, sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul]
  have h3 := mul_le_mul_of_nonneg_left (l.log_sum_le hL0 hL N) (show 0 ≤ t / 2 * (l.v + b) by positivity)
  have e : (N : ℝ) * (l.ζ + (2 * t)⁻¹ * l.budget L N) = N * l.ζ + N * l.budget L N / (2 * t) := by field_simp
  rw [e]; linarith

/-- **The rate, with a weight the agent can compute.** `t = √(N / (v + b))` needs neither the true world nor the miss. If pay is exactly
linear and nothing is handed back or drifts, the loss per episode is the maximiser's error plus terms that vanish like `d log N / √N`.
Otherwise `budget` and `cap` grow with `N` and are multiplied by `√N` here: a steady miss `ζ` leaves a term of order `N^(3/2) ζ²`. Then a larger
`v` or another `t` in `loss` is needed. -/
theorem loss_rate (hL0 : 0 ≤ L) (hL : ∀ n ω, l.φ n ω ⬝ᵥ l.φ n ω ≤ L) (hb : ∀ n ω, l.s n ω ≤ b) (hb0 : 0 ≤ b)
    {N : ℕ} (hN : 0 < N) {C δ : ℕ → Ω → ℝ} (hC : ∀ n, Integrable (C n) Pr) (hδ : ∀ n, Integrable (δ n) Pr)
    (hi : ∀ n ω, ∃ ψ : k → ℝ, C n ω ≤ ψ ⬝ᵥ l.w n + l.ζ ∧
      ψ ⬝ᵥ l.S n ω + √(N / (l.v + b)) / 2 * ψ ⬝ᵥ l.P n ω *ᵥ ψ ≤
        l.φ n ω ⬝ᵥ l.S n ω + √(N / (l.v + b)) / 2 * l.s n ω + δ n ω) :
    ∑ n ∈ range N, ∫ ω, (C n ω - l.pay n ω) ∂Pr ≤
      N * l.ζ + ∑ n ∈ range N, ∫ ω, δ n ω ∂Pr + √(N * (l.v + b)) * ((l.budget L N + l.cap L N) / 2 + √(l.budget L N)) := by
  have hv := l.v_pos
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hH : 0 < l.v + b := by linarith
  have h := l.loss hL0 hL hb hb0 (Real.sqrt_pos.2 (div_pos hN' hH)) hC hδ hi N
  refine h.trans (le_of_eq ?_)
  rw [← mul_assoc, Real.sqrt_mul (by positivity) (l.budget L N), Real.sqrt_div hN'.le, Real.sqrt_mul hN'.le]
  have a1 : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN'
  have a2 : 0 < √(l.v + b) := Real.sqrt_pos.2 hH
  have e1 : (N : ℝ) = √N ^ 2 := (Real.sq_sqrt hN'.le).symm
  have e2 : l.v + b = √(l.v + b) ^ 2 := (Real.sq_sqrt hH.le).symm
  have t1 : (N : ℝ) * l.budget L N / (2 * (√N / √(l.v + b))) = √N * √(l.v + b) * l.budget L N / 2 := by
    field_simp; rw [Real.sq_sqrt hN'.le]; ring
  have t2 : √(N : ℝ) / √(l.v + b) / 2 * (l.v + b) = √N * √(l.v + b) / 2 := by
    field_simp; rw [Real.sq_sqrt hH.le]
  rw [t1, t2]; ring

end Life

/-! ### An actual agent

`Life` lets features come from anywhere. Here they come from a rule that reads only the KDA memory, so the theorem is about a program. -/

section Agent

variable {Pr : Measure Ω} [IsProbabilityMeasure Pr] {ℱ : Filtration ℕ mΩ}

/-- What is given from outside: a memory to start with, the true weights of every episode, noise, and the set `X` of feature vectors
behaviours can have. `keep n` is what the memory does to its coverage after the exact write of episode `n`: nothing, a compression, or
forgetting. `ok n` is any property of the coverage before episode `n` that is preserved. -/
structure Scene (k : Type*) [Fintype k] [DecidableEq k] (Pr : Measure Ω) (ℱ : Filtration ℕ mΩ) (X : Set (k → ℝ)) (b : ℝ) where
  v : ℝ
  v_pos : 0 < v
  P0 : Matrix k k ℝ
  S0 : k → ℝ
  w : ℕ → k → ℝ
  ε : ℕ → Ω → ℝ
  ε_meas : ∀ n, Measurable[ℱ (n + 1)] (ε n)
  ε_sq : ∀ n, Integrable (fun ω => ε n ω ^ 2) Pr
  ε_mean : ∀ n, Pr[ε n | ℱ n] =ᵐ[Pr] 0
  ε_var : ∀ n, Pr[fun ω => ε n ω ^ 2 | ℱ n] ≤ᵐ[Pr] fun _ => v
  keep : ℕ → Matrix k k ℝ → Matrix k k ℝ
  keep_meas : ∀ n, Measurable (keep n)
  ok : ℕ → Matrix k k ℝ → Prop
  ok_zero : ok 0 P0
  ok_pos : ∀ n P, ok n P → P.PosDef
  ok_var : ∀ n P, ok n P → ∀ x ∈ X, x ⬝ᵥ P *ᵥ x ≤ b
  ok_keep : ∀ n P, ok n P → ∀ x ∈ X, ok (n + 1) (keep n (Belief.stepP v x P))
  /-- The memory never claims more precision than the exact write would. -/
  keep_ge : ∀ n P, ok n P → ∀ x ∈ X, (keep n (Belief.stepP v x P) - Belief.stepP v x P).PosSemidef
  κ : ℕ → ℝ
  τ : ℕ → ℝ
  τ_nonneg : ∀ n, 0 ≤ τ n
  κ_nonneg : ∀ n, 0 ≤ κ n
  keep_volume : ∀ n P, ok n P → ∀ x ∈ X, Real.log (keep n (Belief.stepP v x P)).det ≤ Real.log (Belief.stepP v x P).det + κ n
  keep_energy : ∀ n P, ok n P → ∀ x ∈ X, ∀ μ,
    Belief.energy (keep n (Belief.stepP v x P)) μ (w (n + 1)) ≤ Belief.energy (Belief.stepP v x P) μ (w n) + τ n

namespace Scene

variable {X : Set (k → ℝ)} {b : ℝ} (W : Scene k Pr ℱ X b) (f : Matrix k k ℝ × (k → ℝ) → k → ℝ)

/-- The memory of an agent that tries `f memory` each episode. -/
noncomputable def state : ℕ → Ω → Matrix k k ℝ × (k → ℝ)
  | 0, _ => (W.P0, W.S0)
  | n + 1, ω =>
    (W.keep n (Belief.stepP W.v (f (state n ω)) (state n ω).1),
      (state n ω).2 + (f (state n ω) ⬝ᵥ W.w n + W.ε n ω - f (state n ω) ⬝ᵥ (state n ω).2) •
        Belief.gain W.v (state n ω).1 (f (state n ω)))

variable {f}

lemma state_meas (hf : Measurable f) (n : ℕ) : Measurable[ℱ n] (W.state f n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have hz := ih.mono (ℱ.mono n.le_succ) le_rfl
    have hε := W.ε_meas n
    let _ : MeasurableSpace Ω := ℱ (n + 1)
    have hφ := hf.comp hz
    have hg := meas_gain W.v hz.fst hφ
    refine ((W.keep_meas n).comp (meas_kda hg hφ measurable_const hz.fst)).prodMk (Measurable.of_eval fun i => ?_)
    exact ((measurable_pi_apply i).comp hz.snd).add
      ((((meas_dot hφ measurable_const).add hε).sub (meas_dot hφ hz.snd)).mul (hg i))

lemma state_ok (hX : ∀ z, f z ∈ X) (n : ℕ) (ω : Ω) : W.ok n (W.state f n ω).1 := by
  induction n with
  | zero => exact W.ok_zero
  | succ n ih => exact W.ok_keep n _ ih _ (hX _)

/-- The life that agent leads. Pay is linear in the features here, so there is no miss. -/
noncomputable def life (hf : Measurable f) (hX : ∀ z, f z ∈ X) : Life k Pr ℱ where
  v := W.v
  v_pos := W.v_pos
  P0 := W.P0
  S0 := W.S0
  w := W.w
  φ n ω := f (W.state f n ω)
  φ_meas n := hf.comp (W.state_meas hf n)
  pay n ω := f (W.state f n ω) ⬝ᵥ W.w n
  pay_meas n := by
    have h := W.state_meas hf n
    let _ : MeasurableSpace Ω := ℱ n
    exact meas_dot (hf.comp h) measurable_const
  ζ := 0
  miss n ω := by simp
  ε := W.ε
  ε_meas := W.ε_meas
  ε_sq := W.ε_sq
  ε_mean := W.ε_mean
  ε_var := W.ε_var
  P n ω := (W.state f n ω).1
  S n ω := (W.state f n ω).2
  P_meas n := (W.state_meas hf n).fst
  S_meas n := (W.state_meas hf n).snd
  P_zero _ := rfl
  S_zero _ := rfl
  pos n ω := W.ok_pos _ _ (W.state_ok hX n ω)
  S_succ _ _ := rfl
  τ := W.τ
  κ := W.κ
  τ_nonneg := W.τ_nonneg
  κ_nonneg := W.κ_nonneg
  keep_energy n ω := W.keep_energy n _ (W.state_ok hX n ω) _ (hX _) _
  keep_volume n ω := W.keep_volume n _ (W.state_ok hX n ω) _ (hX _)
  keep_trace n ω := trace_inv_anti (Belief.stepP_posDef W.v_pos (W.ok_pos _ _ (W.state_ok hX n ω)))
    (W.ok_pos _ _ (W.state_ok hX (n + 1) ω)) (W.keep_ge n _ (W.state_ok hX n ω) _ (hX _))

/-- All the information the life can buy: the room the prior leaves and the volume the kept coverage handed back. -/
noncomputable def info (L : ℝ) (N : ℕ) : ℝ := room W.v L N W.P0 + ∑ i ∈ range N, W.κ i

/-- All the surprise the life can hold: the prior's at the true world, what drift adds, what noise can add. -/
noncomputable def budget (L : ℝ) (N : ℕ) : ℝ := Belief.energy W.P0 W.S0 (W.w 0) + ∑ i ∈ range N, W.τ i + W.info L N

/-- **The agent.** `X` is any set of feature vectors, finite or not. The rule picks one whose predicted pay plus `t / 2` times
variance, both read from its lossy memory, is within `δ n` of the best in `X`, where `δ` is
measured only at the memories the agent really has and counts on average. Against every sequence of rivals from `X` fixed in advance, even
the best one of each episode, it falls short by at most this. -/
theorem agent_loss [Nonempty k] {t : ℝ} (ht : 0 < t) (hf : Measurable f) (hX : ∀ z, f z ∈ X) {L : ℝ} (hL0 : 0 ≤ L)
    (hL : ∀ x ∈ X, x ⬝ᵥ x ≤ L) (hb0 : 0 ≤ b) {δ : ℕ → Ω → ℝ} (hδ : ∀ n, Integrable (δ n) Pr)
    (hi : ∀ n ω, let z := W.state f n ω; ∀ x ∈ X, x ⬝ᵥ z.2 + t / 2 * x ⬝ᵥ z.1 *ᵥ x ≤
      f z ⬝ᵥ z.2 + t / 2 * f z ⬝ᵥ z.1 *ᵥ f z + δ n ω) {x : ℕ → k → ℝ} (hx : ∀ n, x n ∈ X) (N : ℕ) :
    ∑ n ∈ range N, (x n ⬝ᵥ W.w n - ∫ ω, f (W.state f n ω) ⬝ᵥ W.w n ∂Pr) ≤ ∑ n ∈ range N, ∫ ω, δ n ω ∂Pr +
      N * W.budget L N / (2 * t) + t / 2 * (W.v + b) * W.info L N + √(N * ((W.v + b) * W.budget L N)) := by
  set l := W.life hf hX with hl
  have h := l.loss (b := b) hL0 (fun _ _ => hL _ (hX _)) (fun n ω => W.ok_var _ _ (W.state_ok hX n ω) _ (hX _)) hb0 ht (δ := δ)
    (C := fun n _ => x n ⬝ᵥ W.w n) (fun _ => integrable_const _) hδ
    (fun n ω => ⟨x n, le_of_eq (add_zero _).symm, hi n ω _ (hx n)⟩) N
  have hB : l.budget L N = W.budget L N := by
    have e : l.budget L N = Belief.energy W.P0 W.S0 (W.w 0) + W.info L N + N * ((0 : ℝ) ^ 2 / W.v) + ∑ i ∈ range N, W.τ i := rfl
    rw [e, budget]; ring
  have ipay : ∀ n, Integrable (fun ω => f (W.state f n ω) ⬝ᵥ W.w n) Pr := fun n => by
    refine (integrable_const (L * (W.w n ⬝ᵥ W.w n) + 1)).mono' ((l.pay_meas n).mono (ℱ.le _) le_rfl).aestronglyMeasurable
      (Filter.Eventually.of_forall fun ω => ?_)
    have h := Finset.sum_mul_sq_le_sq_mul_sq univ (f (W.state f n ω)) (W.w n)
    have e : ∀ x : k → ℝ, ∑ i, x i ^ 2 = x ⬝ᵥ x := fun x => sum_congr rfl fun i _ => sq (x i)
    rw [e, e] at h
    have h2 : (f (W.state f n ω) ⬝ᵥ W.w n) ^ 2 ≤ L * (W.w n ⬝ᵥ W.w n) :=
      h.trans (mul_le_mul_of_nonneg_right (hL _ (hX _)) (by simpa using dotProduct_star_self_nonneg (W.w n)))
    rw [← sq_abs] at h2
    rw [Real.norm_eq_abs]; nlinarith [sq_nonneg (|f (W.state f n ω) ⬝ᵥ W.w n| - 1)]
  have e1 : ∀ n, ∫ ω, (x n ⬝ᵥ W.w n - l.pay n ω) ∂Pr = x n ⬝ᵥ W.w n - ∫ ω, f (W.state f n ω) ⬝ᵥ W.w n ∂Pr := fun n => by
    change ∫ ω, (x n ⬝ᵥ W.w n - f (W.state f n ω) ⬝ᵥ W.w n) ∂Pr = _
    rw [integral_sub (integrable_const _) (ipay n)]; simp
  rw [hB] at h
  simp only [e1] at h
  refine h.trans (le_of_eq ?_)
  change N * (0 : ℝ) + _ + N * W.budget L N / (2 * t) + t / 2 * (W.v + b) * W.info L N + √(N * ((W.v + b) * W.budget L N)) = _
  rw [mul_zero, zero_add]

/-- A still world and any memory that only ever errs towards uncertainty. Energy needs no assumption: it comes free. -/
def still (v : ℝ) (v_pos : 0 < v) (P0 : Matrix k k ℝ) (S0 w : k → ℝ) (ε : ℕ → Ω → ℝ) (ε_meas : ∀ n, Measurable[ℱ (n + 1)] (ε n))
    (ε_sq : ∀ n, Integrable (fun ω => ε n ω ^ 2) Pr) (ε_mean : ∀ n, Pr[ε n | ℱ n] =ᵐ[Pr] 0)
    (ε_var : ∀ n, Pr[fun ω => ε n ω ^ 2 | ℱ n] ≤ᵐ[Pr] fun _ => v) (keep : ℕ → Matrix k k ℝ → Matrix k k ℝ)
    (keep_meas : ∀ n, Measurable (keep n)) (ok : ℕ → Matrix k k ℝ → Prop) (ok_zero : ok 0 P0) (ok_pos : ∀ n P, ok n P → P.PosDef)
    (ok_var : ∀ n P, ok n P → ∀ x ∈ X, x ⬝ᵥ P *ᵥ x ≤ b) (ok_keep : ∀ n P, ok n P → ∀ x ∈ X, ok (n + 1) (keep n (Belief.stepP v x P)))
    (keep_ge : ∀ n P, ok n P → ∀ x ∈ X, (keep n (Belief.stepP v x P) - Belief.stepP v x P).PosSemidef) (κ : ℕ → ℝ)
    (κ_nonneg : ∀ n, 0 ≤ κ n) (keep_volume : ∀ n P, ok n P → ∀ x ∈ X,
      Real.log (keep n (Belief.stepP v x P)).det ≤ Real.log (Belief.stepP v x P).det + κ n) : Scene k Pr ℱ X b where
  v := v
  v_pos := v_pos
  P0 := P0
  S0 := S0
  w _ := w
  ε := ε
  ε_meas := ε_meas
  ε_sq := ε_sq
  ε_mean := ε_mean
  ε_var := ε_var
  keep := keep
  keep_meas := keep_meas
  ok := ok
  ok_zero := ok_zero
  ok_pos := ok_pos
  ok_var := ok_var
  ok_keep := ok_keep
  keep_ge := keep_ge
  κ := κ
  τ _ := 0
  τ_nonneg _ := le_rfl
  κ_nonneg := κ_nonneg
  keep_volume := keep_volume
  keep_energy n P h x hx μ := by
    rw [add_zero]
    exact energy_anti (Belief.stepP_posDef v_pos (ok_pos n P h)) (ok_pos _ _ (ok_keep n P h x hx)) (keep_ge n P h x hx) μ w

/-- The exact memory, for any positive definite start: every hypothesis holds, with nothing handed back. -/
def exact (v : ℝ) (v_pos : 0 < v) (P0 : Matrix k k ℝ) (P0_pos : P0.PosDef) (S0 w : k → ℝ) (ε : ℕ → Ω → ℝ)
    (ε_meas : ∀ n, Measurable[ℱ (n + 1)] (ε n)) (ε_sq : ∀ n, Integrable (fun ω => ε n ω ^ 2) Pr) (ε_mean : ∀ n, Pr[ε n | ℱ n] =ᵐ[Pr] 0)
    (ε_var : ∀ n, Pr[fun ω => ε n ω ^ 2 | ℱ n] ≤ᵐ[Pr] fun _ => v) (hb : ∀ x ∈ X, x ⬝ᵥ P0 *ᵥ x ≤ b) : Scene k Pr ℱ X b :=
  still v v_pos P0 S0 w ε ε_meas ε_sq ε_mean ε_var (fun _ Q => Q) (fun _ => measurable_id)
    (fun _ P => P.PosDef ∧ ∀ x ∈ X, x ⬝ᵥ P *ᵥ x ≤ b) ⟨P0_pos, hb⟩ (fun _ _ h => h.1) (fun _ _ h => h.2)
    (fun _ P h x _ => ⟨Belief.stepP_posDef v_pos h.1, fun y hy => (step_form_le v_pos h.1 y).trans (h.2 y hy)⟩)
    (fun _ P _ x _ => by simpa using Matrix.PosSemidef.zero) (fun _ => 0) (fun _ => le_rfl) (fun _ _ _ _ _ => by simp)

/-- A world whose weights move from episode to episode, and a memory that adds `ρ n` to every variance after each write. The hypotheses are
met for any path of the weights, any bounded set of behaviours and any positive `ρ` with bounded sums. The prices are `|d|² / ρ` in energy
and `ρ` times the total precision in volume. -/
noncomputable def drifting [Nonempty k] (v : ℝ) (v_pos : 0 < v) (P0 : Matrix k k ℝ) (P0_pos : P0.PosDef) (S0 : k → ℝ) (w : ℕ → k → ℝ) (ε : ℕ → Ω → ℝ)
    (ε_meas : ∀ n, Measurable[ℱ (n + 1)] (ε n)) (ε_sq : ∀ n, Integrable (fun ω => ε n ω ^ 2) Pr) (ε_mean : ∀ n, Pr[ε n | ℱ n] =ᵐ[Pr] 0)
    (ε_var : ∀ n, Pr[fun ω => ε n ω ^ 2 | ℱ n] ≤ᵐ[Pr] fun _ => v) {b0 L B : ℝ} (hb : ∀ x ∈ X, x ⬝ᵥ P0 *ᵥ x ≤ b0) (hL0 : 0 ≤ L)
    (hL : ∀ x ∈ X, x ⬝ᵥ x ≤ L) (ρ : ℕ → ℝ) (hρ : ∀ n, 0 < ρ n) (hB : ∀ n, ∑ i ∈ range n, ρ i ≤ B) (hbB : b0 + B * L ≤ b) :
    Scene k Pr ℱ X b where
  v := v
  v_pos := v_pos
  P0 := P0
  S0 := S0
  w := w
  ε := ε
  ε_meas := ε_meas
  ε_sq := ε_sq
  ε_mean := ε_mean
  ε_var := ε_var
  keep n Q := Q + ρ n • 1
  keep_meas n := measurable_id.add_const _
  ok n P := P.PosDef ∧ (∀ x ∈ X, x ⬝ᵥ P *ᵥ x ≤ b0 + (∑ i ∈ range n, ρ i) * L) ∧ P⁻¹.trace ≤ P0⁻¹.trace + n * (L / v)
  ok_zero := ⟨P0_pos, by simpa using hb, by simp⟩
  ok_pos _ _ h := h.1
  ok_var n _ h x hx := (h.2.1 x hx).trans (by nlinarith [hB n])
  ok_keep n P h x hx := by
    have hQ := Belief.stepP_posDef (φ := x) v_pos h.1
    have hD : (ρ n • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul (hρ n)
    refine ⟨hQ.add hD, fun y hy => ?_, ?_⟩
    · have h1 := (step_form_le (φ := x) v_pos h.1 y).trans (h.2.1 y hy)
      have h2 := mul_le_mul_of_nonneg_left (hL y hy) (hρ n).le
      rw [add_mulVec, dotProduct_add, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, sum_range_succ, add_mul]
      linarith
    · have h1 := trace_inv_anti hQ (hQ.add hD) (by simpa using hD.posSemidef)
      rw [trace_step v_pos h.1] at h1
      have h2 : x ⬝ᵥ x / v ≤ L / v := div_le_div_of_nonneg_right (hL x hx) v_pos.le
      push_cast; linarith [h.2.2]
  keep_ge n P h x _ := by
    have hD : (ρ n • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul (hρ n)
    simpa using hD.posSemidef
  κ n := ρ n * (P0⁻¹.trace + (n + 1 : ℕ) * (L / v))
  τ n := (w (n + 1) - w n) ⬝ᵥ (w (n + 1) - w n) / ρ n
  τ_nonneg n := div_nonneg (by simpa using dotProduct_star_self_nonneg (w (n + 1) - w n)) (hρ n).le
  κ_nonneg n := mul_nonneg (hρ n).le (add_nonneg P0_pos.inv.posSemidef.trace_nonneg
    (mul_nonneg (Nat.cast_nonneg _) (div_nonneg hL0 v_pos.le)))
  keep_volume n P h x hx := by
    have hQ := Belief.stepP_posDef (φ := x) v_pos h.1
    refine (log_det_add_le hQ (hρ n).le).trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ (hρ n).le) _)
    rw [trace_step v_pos h.1]
    have h2 : x ⬝ᵥ x / v ≤ L / v := div_le_div_of_nonneg_right (hL x hx) v_pos.le
    push_cast; linarith [h.2.2]
  keep_energy n P h x _ μ := by
    have hQ := Belief.stepP_posDef (φ := x) v_pos h.1
    have hD : (ρ n • (1 : Matrix k k ℝ)).PosDef := Matrix.PosDef.one.smul (hρ n)
    have h1 := energy_add_le hQ hD (w n - μ) (w (n + 1) - w n)
    have e : (ρ n • (1 : Matrix k k ℝ))⁻¹ = (ρ n)⁻¹ • 1 :=
      Matrix.inv_eq_right_inv (by rw [smul_mul_smul_comm, mul_inv_cancel₀ (hρ n).ne', one_smul, Matrix.one_mul])
    rw [e, smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul, show w n - μ + (w (n + 1) - w n) = w (n + 1) - μ by abel] at h1
    rw [div_eq_inv_mul]; exact h1

end Scene

end Agent

end Bamdp.OneWorld

section Axioms
open Bamdp.OneWorld
#print axioms energy_add_le
#print axioms energy_anti
#print axioms Life.surprise
#print axioms Life.prediction
#print axioms Life.loss
#print axioms Life.loss_rate
#print axioms Scene.agent_loss
#print axioms Scene.exact
#print axioms Scene.drifting
end Axioms
