import Mathlib.Algebra.Order.Star.Real
import VolumeGrowth
import VolumeWidth

/-!
# How many large uncertainties can remain after bounded-error readings?

A one-turn response y in a Euclidean space satisfies ‖y − K θ‖ ≤ η for
every still possible parameter, whenever the row has already been lived.
Each block K has squared Frobenius norm at most one. Errors may be fixed
functions, correlated, or fresh. Only the support bound is used.

For a proof choose any m and v with (1+v)^m ≥ (1+R²/(d η²))^d, where
‖θ‖ ≤ R in d dimensions. Start the proof matrix at λI, λ=mη²/R².
A block whose leverage exceeds v multiplies the determinant by more than
1+v. At m such blocks this would violate the trace bound. Every other
block has response diameter at most 2η(1+√(2mv)), including both errors.

Only the proof keeps this certificate. The bound holds simultaneously for
all admissible pairs (m,v) for the same Bayes value.
-/

namespace RobustVolume
noncomputable section
open Matrix Finset

variable {D J : Type} [Fintype D] [Fintype J]

def sqLen (x : D → ℝ) := x ⬝ᵥ x

theorem sqLen_nonneg (x : D → ℝ) : 0 ≤ sqLen x :=
  sum_nonneg fun i _ => mul_self_nonneg (x i)

/-- A Euclidean ball with a squared radius. -/
def Close (r : ℝ) (x y : D → ℝ) := sqLen (x - y) ≤ r^2

theorem Close.symm {r : ℝ} {x y : D → ℝ} (h : Close r x y) : Close r y x := by
  unfold Close sqLen at *
  rw [← neg_sub]
  simpa only [neg_dotProduct, dotProduct_neg, neg_neg]

theorem Close.add {r s : ℝ} {x y z : D → ℝ} (hr : 0 ≤ r) (hs : 0 ≤ s)
    (h : Close r x y) (g : Close s y z) : Close (r+s) x z := by
  have hcs : ((x-y) ⬝ᵥ (y-z))^2 ≤ sqLen (x-y) * sqLen (y-z) := by
    simpa only [sqLen, dotProduct, sq] using sum_mul_sq_le_sq_mul_sq univ (x-y) (y-z)
  have hm := hcs.trans (mul_le_mul h g (sqLen_nonneg _) (sq_nonneg _))
  have hcross : (x-y) ⬝ᵥ (y-z) ≤ r*s := by nlinarith [mul_nonneg hr hs]
  change (x-z) ⬝ᵥ (x-z) ≤ _
  rw [show x-z = x-y + (y-z) by abel, add_dotProduct, dotProduct_add,
    dotProduct_add, dotProduct_comm (y-z) (x-y)]
  unfold Close sqLen at h g
  linarith

theorem close_common {r : ℝ} {x y z : D → ℝ} (hr : 0 ≤ r)
    (h : Close r x z) (g : Close r y z) : sqLen (x-y) ≤ 4*r^2 := by
  have he := h.add hr hr g.symm
  exact le_trans he (le_of_eq (by ring))

/-- λ is explicitly linked to the response error. The certificate is useful
    when the cost of a query at the resulting scale is also controlled. -/
structure Scale (D : Type) [Fintype D] where
  R : ℝ
  η : ℝ
  v : ℝ
  m : ℕ
  lam : ℝ
  R_pos : 0 < R
  eta_pos : 0 < η
  v_pos : 0 < v
  m_pos : 0 < m
  lam_pos : 0 < lam
  balance : lam * R^2 = m * η^2
  cover : (1 + R^2 / ((Fintype.card D : ℝ) * η^2)) ^ Fintype.card D ≤ (1+v)^m

namespace Scale
variable (C : Scale D)

def radius : ℝ := 2 * C.η * Real.sqrt (2 * C.m * C.v)
def width : ℝ := 2 * C.η * (1 + Real.sqrt (2 * C.m * C.v))

theorem radius_nonneg : 0 ≤ C.radius :=
  mul_nonneg (mul_nonneg (by norm_num) C.eta_pos.le) (Real.sqrt_nonneg _)

theorem radius_sq : C.radius^2 = C.v * (8 * C.m * C.η^2) := by
  rw [radius, mul_pow, Real.sq_sqrt (mul_nonneg (by positivity) C.v_pos.le)]
  ring

theorem response_bound {x y z u : J → ℝ}
    (h : Close C.η x y) (g : Close C.radius y z) (l : Close C.η u z) :
    Close C.width x u := by
  have he := (h.add C.eta_pos.le C.radius_nonneg g).add
    (add_nonneg C.eta_pos.le C.radius_nonneg) C.eta_pos.le l.symm
  rw [show C.width = C.η + C.radius + C.η by unfold width radius; ring]
  exact he

variable [DecidableEq D]

/-- A history-dependent certificate. The first four fields concern the
    matrix alone. The last is the energy of each possible difference. -/
structure Valid (C : Scale D) {Ω : Type*} (θ : Ω → D → ℝ) (active : Ω → Prop)
    (A : Matrix D D ℝ) (n : ℕ) : Prop where
  pos : A.PosDef
  small : n < C.m
  upper : A.trace ≤ (Fintype.card D : ℝ) * C.lam + n
  lower : C.lam ^ Fintype.card D * (1+C.v)^n ≤ A.det
  energy : ∀ ω ν, active ω → active ν →
    (θ ω - θ ν) ⬝ᵥ (A *ᵥ (θ ω - θ ν)) ≤ 4 * C.lam * C.R^2 + 4 * n * C.η^2

variable {Ω : Type*} {θ : Ω → D → ℝ} {active : Ω → Prop}
    {A : Matrix D D ℝ} {n : ℕ}

theorem start (θ : Ω → D → ℝ) (active : Ω → Prop) (hr : ∀ ω, sqLen (θ ω) ≤ C.R^2) :
    C.Valid θ active (C.lam • (1 : Matrix D D ℝ)) 0 := by
  refine ⟨Matrix.PosDef.one.smul C.lam_pos, C.m_pos, ?_, ?_, ?_⟩
  · rw [trace_smul, trace_one, smul_eq_mul, Nat.cast_zero, add_zero, mul_comm]
  · simp
  · intro ω ν _ _
    have he (w : Ω) : Close C.R (θ w) 0 := by simpa only [Close, sub_zero] using hr w
    have hx := close_common C.R_pos.le (he ω) (he ν)
    rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]
    unfold sqLen at hx
    push_cast
    linarith [mul_le_mul_of_nonneg_left hx C.lam_pos.le]

variable {C}

theorem Valid.restrict (h : C.Valid θ active A n) {s : Ω → Prop}
    (hs : ∀ ω, s ω → active ω) : C.Valid θ s A n :=
  ⟨h.pos, h.small, h.upper, h.lower, fun ω ν hw hn => h.energy ω ν (hs ω hw) (hs ν hn)⟩

theorem Valid.narrow (h : C.Valid θ active A n) (K : Matrix J D ℝ)
    (ht : (K * A⁻¹ * Kᵀ).trace ≤ C.v)
    (ω ν : Ω) (hw : active ω) (hn : active ν) :
    Close C.radius (K *ᵥ θ ω) (K *ᵥ θ ν) := by
  let z := θ ω - θ ν
  have hz : 0 ≤ z ⬝ᵥ (A *ᵥ z) := by
    simpa only [star_trivial] using h.pos.posSemidef.dotProduct_mulVec_nonneg z
  have ha : z ⬝ᵥ (A *ᵥ z) ≤ 8 * C.m * C.η^2 := by
    have he := h.energy ω ν hw hn
    have hm : (n:ℝ) ≤ C.m := by exact_mod_cast h.small.le
    unfold z
    linarith [C.balance, mul_le_mul_of_nonneg_right hm (sq_nonneg C.η)]
  rw [Close, sqLen, ← mulVec_sub, C.radius_sq]
  exact (row_width h.pos K z).trans ((mul_le_mul_of_nonneg_right ht hz).trans
    (mul_le_mul_of_nonneg_left ha C.v_pos.le))

variable [Nonempty D]

/-- Trace budget at the last possible mark. -/
theorem cap (C : Scale D) (hp : A.PosDef)
    (ht : A.trace ≤ (Fintype.card D : ℝ) * C.lam + C.m) :
    A.det ≤ C.lam ^ Fintype.card D * (1+C.v)^C.m := by
  have hd : 0 < (Fintype.card D : ℝ) := by exact_mod_cast Fintype.card_pos
  have he : ((Fintype.card D : ℝ) * C.lam + C.m) / Fintype.card D =
      C.lam * (1 + C.R^2 / ((Fintype.card D : ℝ) * C.η^2)) := by
    have hη := C.eta_pos
    field_simp
    linarith [C.balance]
  apply (det_upper hp).trans
  have hle := div_le_div_of_nonneg_right ht hd.le
  rw [he] at hle
  refine (pow_le_pow_left₀ (div_nonneg hp.posSemidef.trace_nonneg hd.le)
    hle (Fintype.card D)).trans ?_
  rw [mul_pow]
  exact mul_le_mul_of_nonneg_left C.cover (pow_nonneg C.lam_pos.le _)

variable [DecidableEq J]

/-- One high-leverage block from the lived episode pays for the whole mark.
    It is enough that the new support is consistent with this single block. -/
theorem Valid.extend (h : C.Valid θ active A n) {s : Ω → Prop}
    (hs : ∀ ω, s ω → active ω) (K : Matrix J D ℝ) (y : J → ℝ)
    (hk : (Kᵀ * K).trace ≤ 1) (hv : C.v < (K * A⁻¹ * Kᵀ).trace)
    (hy : ∀ ω, s ω → Close C.η (K *ᵥ θ ω) y) :
    C.Valid θ s (A + Kᵀ * K) (n+1) := by
  have hp : (A + Kᵀ * K).PosDef := h.pos.add_posSemidef (by
    simpa only [conjTranspose_eq_transpose_of_trivial] using
      Matrix.posSemidef_conjTranspose_mul_self K)
  have ht : (A + Kᵀ * K).trace ≤ (Fintype.card D : ℝ) * C.lam + (↑(n+1 : ℕ) : ℝ) := by
    rw [trace_add, Nat.cast_add, Nat.cast_one]
    linarith [h.upper]
  have hl : C.lam ^ Fintype.card D * (1+C.v)^(n+1) < (A + Kᵀ * K).det := by
    rw [pow_succ, ← mul_assoc]
    calc
      _ ≤ A.det * (1+C.v) :=
        mul_le_mul_of_nonneg_right h.lower (add_nonneg zero_le_one C.v_pos.le)
      _ < A.det * (1+(K * A⁻¹ * Kᵀ).trace) :=
        mul_lt_mul_of_pos_left (by linarith) h.pos.det_pos
      _ ≤ _ := det_growth h.pos K
  refine ⟨hp, ?_, ht, hl.le, ?_⟩
  · rcases (Nat.succ_le_of_lt h.small).eq_or_lt with he | he
    · change n + 1 = C.m at he
      rw [he] at ht hl
      exact False.elim ((C.cap hp ht).not_gt hl)
    · exact he
  · intro ω ν hw hn
    have he := h.energy ω ν (hs ω hw) (hs ν hn)
    have hr := close_common C.eta_pos.le (hy ω hw) (hy ν hn)
    rw [add_mulVec, dotProduct_add, ← mulVec_mulVec,
      dotProduct_transpose_mulVec, Nat.cast_add, Nat.cast_one]
    unfold sqLen at hr
    rw [← mulVec_sub] at hr
    linarith

#print axioms start
#print axioms Valid.narrow
#print axioms Valid.extend
#print axioms response_bound

end Scale
end
end RobustVolume
