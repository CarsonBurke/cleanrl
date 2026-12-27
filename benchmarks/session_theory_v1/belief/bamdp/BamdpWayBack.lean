import BamdpMemoryInside
import BamdpExactBody

/-!
# The way back through a life of writes, one small step for each turn

`BamdpMemoryInside` left open what its pull costs: the slope of a whole life by the weights, in which every landing writes the readout `M` and the doubt
`P`, and every later act reads them. Here it is, exactly. Tell each landing by its surprise `z`, in widths of the forecast, `width² = v + f·Pf`:
the landing is `M f + width z`, the write adds `z hᵀ` to `M` and takes `h hᵀ` from `P`, `h = P f / width`.

* `by_the_new`: the agent's own beliefs AFTER the landing are the slopes. The landing moves with the key by the new readout, and `h` moves by
  the new doubt over the width.
* `turn_back`, `wayBack`, `life_runs`: so the pulls go back turn by turn. The pull on the key is `M⁺ᵀ X + P⁺ (Gᵀ z - 2 K h) / width`, with `X`, `G`, `K` the pulls on the
  landing, the new readout and the new doubt. The first part is what the act does to the body; **the second is the worth of what the landing teaches**.
* `undone`: going back, `z` and `h` give the old memory from the new. What is kept is `x`, `z` and `h` for each turn, not a memory a turn.
* `at_birth`: any weighing of lives weighs their pulls. `told_wrong`: where the return bends down by at most `L`, a step set by a pull that is off by
  `e` still gains `(|g|² - |e|²) / (2 L)`.

The formulas and what need be kept are Astra's; that slopes be asked only of true doubts, and that no width is nought while `v > 0`, the reviewer's. Run against a
machine's own slopes, twelve turns, an actor that reads `M` and `P`: the same to 1e-15. For 1,000 turns, 17 numbers seen and keys of 256, what is kept
is about 1.2 MB, where the memories would take 280.

Limits.
* **One body is not the belief.** `z` is held while the weights move. Averaged over all bodies the belief allows, with normal surprises, that is the forecast's own
  slope (by hand; the passage from `at_birth` to that law isn't proved here). It is a yardstick, not a thing the agent has: in the one body lived in, other
  acts would have met other surprises. Two turns, `x' = a B + noise`, `v = 1/4`, `a = 1/2`, nothing known, pay as forecast: in the body `B = -2` these pulls have mean .75 and that
  body's own slope is -.50 (reviewer, by hand and lived). With the pay that came it is -.25; but over longer lives that too can point the wrong way.
* **Exact is not tame.** The pulls are a product of the slopes of single turns. In a small body that is contracting and well known the noise of one life's pull grows
  as the root of the turns; ill known, or near neutral, or expanding, it soon drowns the pull (reviewer). In a body that hits the ground expect the last.
* Keys and acts must have slopes, so no corners. At `v = 0` a key wholly known has no width, and there the way back breaks.
* The weights are held through the life, as in `BamdpMemoryInside`. No `Agent` is built here.
-/

namespace BamdpWayBack

open Finset Matrix

variable {o k ι : Type*} [Fintype o] [Fintype k] [Fintype ι]

/-- How wide a landing at key `f` is foreseen to be. -/
noncomputable def wide (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) : ℝ := √(v + f ⬝ᵥ P *ᵥ f)

/-- The way a landing writes. -/
noncomputable def way (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) : k → ℝ := (wide v P f)⁻¹ • (P *ᵥ f)

/-- The landing, `z` widths off the forecast. -/
noncomputable def land (v : ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (f : k → ℝ) (z : o → ℝ) : o → ℝ :=
  M *ᵥ f + wide v P f • z

/-- The readout after the write. -/
noncomputable def read (v : ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (f : k → ℝ) (z : o → ℝ) : Matrix o k ℝ :=
  M + vecMulVec z (way v P f)

/-- The doubt left after the write. -/
noncomputable def left (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) : Matrix k k ℝ :=
  P - vecMulVec (way v P f) (way v P f)

/-- Sum of the products, place by place. -/
def on {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) : ℝ := ∑ i, A i ⬝ᵥ B i

/-- A curve of vectors with its slope. -/
def Runs {m : Type*} (c : ℝ → m → ℝ) (c' : m → ℝ) (t : ℝ) : Prop := ∀ i, HasDerivAt (fun s => c s i) (c' i) t

/-- A curve of matrices with its slope. -/
def Runs₂ {m n : Type*} (c : ℝ → Matrix m n ℝ) (c' : Matrix m n ℝ) (t : ℝ) : Prop :=
  ∀ i, Runs (fun s => c s i) (c' i) t

section turn

variable {v t : ℝ} {M : ℝ → Matrix o k ℝ} {P : ℝ → Matrix k k ℝ} {f : ℝ → k → ℝ}
  {M' : Matrix o k ℝ} {P' : Matrix k k ℝ} {f' : k → ℝ}

omit [Fintype o] in
theorem dot {a b : ℝ → k → ℝ} {a' b' : k → ℝ} (ha : Runs a a' t) (hb : Runs b b' t) :
    HasDerivAt (fun s => a s ⬝ᵥ b s) (a' ⬝ᵥ b t + a t ⬝ᵥ b') t := by
  simp only [dotProduct, ← sum_add_distrib]
  exact HasDerivAt.fun_sum fun i _ => (ha i).mul (hb i)

/-- How the width moves. -/
noncomputable def dwide (v : ℝ) (P P' : Matrix k k ℝ) (f f' : k → ℝ) : ℝ :=
  (wide v P f)⁻¹ * (f ⬝ᵥ P' *ᵥ f) / 2 + way v P f ⬝ᵥ f'

/-- How the way of the write moves. -/
noncomputable def dway (v : ℝ) (P P' : Matrix k k ℝ) (f f' : k → ℝ) : k → ℝ :=
  (wide v P f)⁻¹ • (P' *ᵥ f + P *ᵥ f' - dwide v P P' f f' • way v P f)

theorem wide_runs (sym : (P t)ᵀ = P t) (pos : 0 < v + f t ⬝ᵥ P t *ᵥ f t)
    (hP : Runs₂ P P' t) (hf : Runs f f' t) :
    HasDerivAt (fun s => wide v (P s) (f s)) (dwide v (P t) P' (f t) f') t := by
  have a : Runs (fun s => P s *ᵥ f s) (P' *ᵥ f t + P t *ᵥ f') t := fun i => dot (hP i) hf
  have b := ((dot hf a).const_add v).sqrt pos.ne'
  refine b.congr_deriv ?_
  have c : f t ⬝ᵥ P t *ᵥ f' = f' ⬝ᵥ P t *ᵥ f t := by
    rw [dotProduct_mulVec, ← mulVec_transpose, sym, dotProduct_comm]
  have w : √(v + f t ⬝ᵥ P t *ᵥ f t) ≠ 0 := (Real.sqrt_pos.2 pos).ne'
  rw [dwide, way, smul_dotProduct, dotProduct_add, c, dotProduct_comm (P t *ᵥ f t) f', smul_eq_mul, wide]
  field_simp
  ring

theorem way_runs (sym : (P t)ᵀ = P t) (pos : 0 < v + f t ⬝ᵥ P t *ᵥ f t)
    (hP : Runs₂ P P' t) (hf : Runs f f' t) :
    Runs (fun s => way v (P s) (f s)) (dway v (P t) P' (f t) f') t := by
  intro i
  have w : wide v (P t) (f t) ≠ 0 := (Real.sqrt_pos.2 pos).ne'
  have a : HasDerivAt (fun s => (P s *ᵥ f s) i) ((P' *ᵥ f t + P t *ᵥ f') i) t := dot (hP i) hf
  refine (((wide_runs sym pos hP hf).fun_inv w).mul a).congr_deriv ?_
  simp only [dway, way, Pi.smul_apply, Pi.sub_apply, Pi.add_apply, smul_eq_mul]
  field_simp
  ring

/-- What the pulls on the landing, the readout and the doubt do to the way of the write. -/
def back (G : Matrix o k ℝ) (K : Matrix k k ℝ) (h : k → ℝ) (z : o → ℝ) : k → ℝ :=
  z ᵥ* G - (K *ᵥ h + h ᵥ* K)

/-- **The pull on the key**: through the NEW readout and the NEW doubt. -/
noncomputable def onKey (v : ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (f : k → ℝ) (z X : o → ℝ)
    (G : Matrix o k ℝ) (K : Matrix k k ℝ) : k → ℝ :=
  X ᵥ* read v M P f z + (wide v P f)⁻¹ • (back G K (way v P f) z ᵥ* left v P f)

/-- The pull on the readout. -/
def onRead (f : k → ℝ) (X : o → ℝ) (G : Matrix o k ℝ) : Matrix o k ℝ := G + vecMulVec X f

/-- The pull on the doubt. -/
noncomputable def onDoubt (v : ℝ) (P : Matrix k k ℝ) (f : k → ℝ) (z X : o → ℝ)
    (G : Matrix o k ℝ) (K : Matrix k k ℝ) : Matrix k k ℝ :=
  K + (wide v P f)⁻¹ • vecMulVec (back G K (way v P f) z) f
    + ((wide v P f)⁻¹ / 2 * (X ⬝ᵥ z - (wide v P f)⁻¹ * (back G K (way v P f) z ⬝ᵥ way v P f))) • vecMulVec f f

theorem on_add {m n : Type*} [Fintype m] [Fintype n] (A B C : Matrix m n ℝ) : on (A + B) C = on A C + on B C := by
  simp only [on, dotProduct, Matrix.add_apply, add_mul, sum_add_distrib]

theorem on_comm {m n : Type*} [Fintype m] [Fintype n] (A B : Matrix m n ℝ) : on A B = on B A := by
  simp only [on, dotProduct_comm]

theorem on_zero {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) : on A 0 = 0 := by simp [on, dotProduct]

theorem on_smul {m n : Type*} [Fintype m] [Fintype n] (c : ℝ) (A C : Matrix m n ℝ) : on (c • A) C = c * on A C := by
  simp only [on, dotProduct, Matrix.smul_apply, smul_eq_mul, mul_assoc, mul_sum]

theorem on_vec {m n : Type*} [Fintype m] [Fintype n] (a : m → ℝ) (b : n → ℝ) (C : Matrix m n ℝ) :
    on (vecMulVec a b) C = a ⬝ᵥ C *ᵥ b := by
  simp only [on, dotProduct, vecMulVec_apply, mulVec, mul_sum]
  exact sum_congr rfl fun i _ => sum_congr rfl fun j _ => by ring

theorem on_runs {m n : Type*} [Fintype m] [Fintype n] (A : Matrix m n ℝ) {C : ℝ → Matrix m n ℝ}
    {C' : Matrix m n ℝ} (h : Runs₂ C C' t) : HasDerivAt (fun s => on A (C s)) (on A C') t :=
  HasDerivAt.fun_sum fun i _ => HasDerivAt.fun_sum fun j _ => (h i j).const_mul (A i j)

omit [Fintype o] in
theorem land_runs (z : o → ℝ) (sym : (P t)ᵀ = P t) (pos : 0 < v + f t ⬝ᵥ P t *ᵥ f t)
    (hM : Runs₂ M M' t) (hP : Runs₂ P P' t) (hf : Runs f f' t) :
    Runs (fun s => land v (M s) (P s) (f s) z)
      (M' *ᵥ f t + M t *ᵥ f' + dwide v (P t) P' (f t) f' • z) t :=
  fun i => (dot (hM i) hf).add ((wide_runs sym pos hP hf).mul_const (z i))

omit [Fintype o] in
theorem read_runs (z : o → ℝ) (sym : (P t)ᵀ = P t) (pos : 0 < v + f t ⬝ᵥ P t *ᵥ f t)
    (hM : Runs₂ M M' t) (hP : Runs₂ P P' t) (hf : Runs f f' t) :
    Runs₂ (fun s => read v (M s) (P s) (f s) z) (M' + vecMulVec z (dway v (P t) P' (f t) f')) t :=
  fun i j => (hM i j).add ((way_runs sym pos hP hf j).const_mul (z i))

theorem left_runs (sym : (P t)ᵀ = P t) (pos : 0 < v + f t ⬝ᵥ P t *ᵥ f t)
    (hP : Runs₂ P P' t) (hf : Runs f f' t) :
    Runs₂ (fun s => left v (P s) (f s)) (P' - (vecMulVec (dway v (P t) P' (f t) f') (way v (P t) (f t))
      + vecMulVec (way v (P t) (f t)) (dway v (P t) P' (f t) f'))) t :=
  fun i j => (hP i j).sub ((way_runs sym pos hP hf i).mul (way_runs sym pos hP hf j))

omit [Fintype o] in
/-- With the doubt held, the landing moves with the key by the NEW readout, and the way of the write by the NEW doubt. -/
theorem by_the_new (z : o → ℝ) (M : Matrix o k ℝ) (P : Matrix k k ℝ) (f f' : k → ℝ) :
    M *ᵥ f' + dwide v P 0 f f' • z = read v M P f z *ᵥ f'
      ∧ dway v P 0 f f' = (wide v P f)⁻¹ • left v P f *ᵥ f' := by
  constructor <;>
  simp [dwide, dway, read, left, add_mulVec, sub_mulVec, vecMulVec_mulVec]

/-- **One turn back.** -/
theorem turn_back (v : ℝ) (M M' : Matrix o k ℝ) (P P' : Matrix k k ℝ) (f f' : k → ℝ) (z X : o → ℝ)
    (G : Matrix o k ℝ) (K : Matrix k k ℝ) :
    X ⬝ᵥ (M' *ᵥ f + M *ᵥ f' + dwide v P P' f f' • z) + on G (M' + vecMulVec z (dway v P P' f f'))
      + on K (P' - (vecMulVec (dway v P P' f f') (way v P f) + vecMulVec (way v P f) (dway v P P' f f')))
    = onKey v M P f z X G K ⬝ᵥ f' + on (onRead f X G) M' + on (onDoubt v P f z X G K) P' := by
  have e : on G (M' + vecMulVec z (dway v P P' f f'))
      + on K (P' - (vecMulVec (dway v P P' f f') (way v P f) + vecMulVec (way v P f) (dway v P P' f f')))
      = on G M' + on K P' + back G K (way v P f) z ⬝ᵥ dway v P P' f f' := by
    rw [on_comm G, on_comm K, sub_eq_add_neg, ← neg_one_smul ℝ (_ + _), on_add, on_add, on_smul, on_add, on_vec, on_vec, on_vec,
      on_comm M', on_comm P', back, sub_dotProduct, add_dotProduct, ← dotProduct_mulVec, ← dotProduct_mulVec,
      dotProduct_comm (K *ᵥ _)]
    ring
  rw [add_assoc, e]
  generalize hb : back G K (way v P f) z = b
  simp only [onKey, onRead, onDoubt, read, left, hb, on_add, on_smul, on_vec, add_dotProduct, smul_dotProduct,
    ← dotProduct_mulVec, add_mulVec, sub_mulVec, vecMulVec_mulVec, dotProduct_add, dotProduct_sub, dotProduct_smul,
    dway, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, smul_eq_mul]
  rw [dwide]
  ring

end turn

/-- An agent and its keys. `n` is the turns left after this one. `key` is where its act by what is seen, readout, doubt and weights takes it; `pay` what the
turn brings, the landing `y` counted. `payLand` is the pay's own pull on the landing; `pull` sends a pull on the key, and the pay with it, back through the choice of act.
Slopes are asked only where `P` can be a doubt. -/
structure Agent (o k ι : Type*) [Fintype o] [Fintype k] [Fintype ι] where
  key : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → k → ℝ
  pay : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → (o → ℝ) → ℝ
  payLand : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → (o → ℝ) → o → ℝ
  pull : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → (o → ℝ) → (k → ℝ) →
    (o → ℝ) × Matrix o k ℝ × Matrix k k ℝ × (ι → ℝ)
  dkey : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) →
    (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → k → ℝ
  dpay : ℕ → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → (o → ℝ) →
    (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → (o → ℝ) → ℝ
  key_runs : ∀ (n : ℕ) {x : ℝ → o → ℝ} {M : ℝ → Matrix o k ℝ} {P : ℝ → Matrix k k ℝ} {u : ℝ → ι → ℝ} {x' M' P' u'} {t : ℝ},
    (P t).PosSemidef → Runs x x' t → Runs₂ M M' t → Runs₂ P P' t → Runs u u' t →
      Runs (fun s => key n (x s) (M s) (P s) (u s)) (dkey n (x t) (M t) (P t) (u t) x' M' P' u') t
  pay_runs : ∀ (n : ℕ) {x y : ℝ → o → ℝ} {M : ℝ → Matrix o k ℝ} {P : ℝ → Matrix k k ℝ} {u : ℝ → ι → ℝ} {x' M' P' u' y'} {t : ℝ},
    (P t).PosSemidef → Runs x x' t → Runs₂ M M' t → Runs₂ P P' t → Runs u u' t → Runs y y' t →
      HasDerivAt (fun s => pay n (x s) (M s) (P s) (u s) (y s)) (dpay n (x t) (M t) (P t) (u t) (y t) x' M' P' u' y') t
  pulls : ∀ n x M P u y φ x' M' P' u' y', P.PosSemidef →
    dpay n x M P u y x' M' P' u' y' + φ ⬝ᵥ dkey n x M P u x' M' P' u'
    = payLand n x M P u y ⬝ᵥ y' + ((pull n x M P u y φ).1 ⬝ᵥ x' + on (pull n x M P u y φ).2.1 M'
      + on (pull n x M P u y φ).2.2.1 P' + (pull n x M P u y φ).2.2.2 ⬝ᵥ u')

variable (A : Agent o k ι) (v : ℝ)

/-- What a life brings whose surprises are `zs`, the memory writing itself at every turn. -/
noncomputable def life : List (o → ℝ) → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) → ℝ
  | [], _, _, _, _ => 0
  | z :: zs, x, M, P, u =>
      let f := A.key zs.length x M P u
      A.pay zs.length x M P u (land v M P f z) + life zs (land v M P f z) (read v M P f z) (left v P f) u

/-- **The way back**: the pulls on what is seen, the readout, the doubt and the weights, last turn first. -/
noncomputable def wayBack : List (o → ℝ) → (o → ℝ) → Matrix o k ℝ → Matrix k k ℝ → (ι → ℝ) →
    (o → ℝ) × Matrix o k ℝ × Matrix k k ℝ × (ι → ℝ)
  | [], _, _, _, _ => (0, 0, 0, 0)
  | z :: zs, x, M, P, u =>
      let f := A.key zs.length x M P u
      let y := land v M P f z
      let r := wayBack zs y (read v M P f z) (left v P f) u
      let X := r.1 + A.payLand zs.length x M P u y
      let q := A.pull zs.length x M P u y (onKey v M P f z X r.2.1 r.2.2.1)
      (q.1, onRead f X r.2.1 + q.2.1, onDoubt v P f z X r.2.1 r.2.2.1 + q.2.2.1, r.2.2.2 + q.2.2.2)

variable {v}

/-- The doubt stays a doubt. -/
theorem left_psd (hv : 0 < v) {P : Matrix k k ℝ} (h : P.PosSemidef) (f : k → ℝ) : (left v P f).PosSemidef := by
  have q : 0 ≤ v + f ⬝ᵥ P *ᵥ f := add_nonneg hv.le (BamdpExactBody.nn h f)
  have e : left v P f = BamdpWorthOfLearning.left v P f := by
    rw [left, way, wide, smul_vecMulVec, vecMulVec_smul, smul_smul, ← mul_inv, Real.mul_self_sqrt q]
    rfl
  rw [e]
  exact BamdpExactBody.left_psd hv.le h f

/-- **The way back gives the slope of the whole life**, writes, and all later acts' heed of them, included. -/
theorem life_runs (hv : 0 < v) (zs : List (o → ℝ)) {x : ℝ → o → ℝ} {M : ℝ → Matrix o k ℝ} {P : ℝ → Matrix k k ℝ}
    {u : ℝ → ι → ℝ} {x' M' P' u'} {t : ℝ} (hx : Runs x x' t) (hM : Runs₂ M M' t) (hP : Runs₂ P P' t) (hu : Runs u u' t)
    (psd : (P t).PosSemidef) :
    HasDerivAt (fun s => life A v zs (x s) (M s) (P s) (u s))
      ((wayBack A v zs (x t) (M t) (P t) (u t)).1 ⬝ᵥ x' + on (wayBack A v zs (x t) (M t) (P t) (u t)).2.1 M'
        + on (wayBack A v zs (x t) (M t) (P t) (u t)).2.2.1 P' + (wayBack A v zs (x t) (M t) (P t) (u t)).2.2.2 ⬝ᵥ u') t := by
  induction zs generalizing x M P x' M' P' with
  | nil => simpa [life, wayBack, on_comm 0, on_zero] using hasDerivAt_const t (0 : ℝ)
  | cons z zs ih =>
    have sym : (P t)ᵀ = P t := BamdpLearntAnyway.sym psd
    have hf := A.key_runs zs.length psd hx hM hP hu
    have op : 0 < v + A.key zs.length (x t) (M t) (P t) (u t) ⬝ᵥ P t *ᵥ A.key zs.length (x t) (M t) (P t) (u t) :=
      add_pos_of_pos_of_nonneg hv (BamdpExactBody.nn psd _)
    have hy := land_runs (f := fun s => A.key zs.length (x s) (M s) (P s) (u s))
      z sym op hM hP hf
    have a := (A.pay_runs zs.length psd hx hM hP hu hy).fun_add
      (ih (x := fun s => land v (M s) (P s) (A.key zs.length (x s) (M s) (P s) (u s)) z)
        (M := fun s => read v (M s) (P s) (A.key zs.length (x s) (M s) (P s) (u s)) z)
        (P := fun s => left v (P s) (A.key zs.length (x s) (M s) (P s) (u s)))
        hy (read_runs (f := fun s => A.key zs.length (x s) (M s) (P s) (u s)) z sym op hM hP hf)
        (left_runs (f := fun s => A.key zs.length (x s) (M s) (P s) (u s)) sym op hP hf) (left_psd hv psd _))
    refine HasDerivAt.congr_deriv (f := fun s => life A v (z :: zs) (x s) (M s) (P s) (u s)) a ?_
    set f := A.key zs.length (x t) (M t) (P t) (u t) with ef
    set y := land v (M t) (P t) f z with ey
    set r := wayBack A v zs y (read v (M t) (P t) f z) (left v (P t) f) (u t) with er
    have c := A.pulls zs.length (x t) (M t) (P t) (u t) y
      (onKey v (M t) (P t) f z (r.1 + A.payLand zs.length (x t) (M t) (P t) (u t) y) r.2.1 r.2.2.1) x' M' P' u'
      (M' *ᵥ f + M t *ᵥ A.dkey zs.length (x t) (M t) (P t) (u t) x' M' P' u'
        + dwide v (P t) P' f (A.dkey zs.length (x t) (M t) (P t) (u t) x' M' P' u') • z) psd
    have b := turn_back v (M t) M' (P t) P' f (A.dkey zs.length (x t) (M t) (P t) (u t) x' M' P' u') z
      (r.1 + A.payLand zs.length (x t) (M t) (P t) (u t) y) r.2.1 r.2.2.1
    rw [add_dotProduct] at b
    simp only [wayBack, ← ef, ← ey, ← er, on_add, add_dotProduct] at b c ⊢
    linear_combination b + c

/-- The same at birth: only the weights move, and any weighing of lives weighs their pulls. -/
theorem at_birth (hv : 0 < v) {O : Type*} [Fintype O] (p : O → ℝ) (zs : O → List (o → ℝ)) (x : o → ℝ) (M : Matrix o k ℝ)
    {P : Matrix k k ℝ} (psd : P.PosSemidef) {u : ℝ → ι → ℝ} {u' : ι → ℝ} {t : ℝ} (hu : Runs u u' t) :
    HasDerivAt (fun s => ∑ w, p w * life A v (zs w) x M P (u s))
      ((∑ w, p w • (wayBack A v (zs w) x M P (u t)).2.2.2) ⬝ᵥ u') t := by
  rw [sum_dotProduct]
  refine HasDerivAt.fun_sum fun w _ => ?_
  have a := life_runs A hv (zs w) (x := fun _ => x) (M := fun _ => M) (P := fun _ => P) (x' := 0) (M' := 0) (P' := 0)
    (fun i => hasDerivAt_const t (x i)) (fun i j => hasDerivAt_const t (M i j)) (fun i j => hasDerivAt_const t (P i j)) hu psd
  refine (a.const_mul (p w)).congr_deriv ?_
  simp [on_zero, smul_dotProduct]

omit [Fintype o] in
/-- **The way back needs neither memory kept**: each write is undone by its surprise and its way. -/
theorem undone (M : Matrix o k ℝ) (P : Matrix k k ℝ) (f : k → ℝ) (z : o → ℝ) :
    read v M P f z - vecMulVec z (way v P f) = M ∧ left v P f + vecMulVec (way v P f) (way v P f) = P :=
  ⟨add_sub_cancel_right _ _, sub_add_cancel _ _⟩

omit [Fintype o] [Fintype k] in
/-- **A pull told wrong costs the square of what is wrong**, where the return bends down by at most `L`. -/
theorem told_wrong {F : (ι → ℝ) → ℝ} {u g : ι → ℝ} {L : ℝ} (hL : 0 < L)
    (bend : ∀ h, F u + ∑ i, g i * h i - L / 2 * ∑ i, h i ^ 2 ≤ F (u + h)) (e : ι → ℝ) :
    F u + (∑ i, g i ^ 2 - ∑ i, e i ^ 2) / (2 * L) ≤ F (u + fun i => (g i + e i) / L) := by
  refine le_trans (le_of_eq ?_) (bend _)
  rw [add_sub_assoc, mul_sum, ← sum_sub_distrib, ← sum_sub_distrib, sum_div]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  field_simp
  ring

#print axioms by_the_new
#print axioms life_runs
#print axioms at_birth
#print axioms undone
#print axioms told_wrong

end BamdpWayBack
