import BamdpWriteRule

/-!
# The far reach of one state with one write

Claims of worth `key · w`, no discount. The link from an act to the next has as its key the difference of the two keys `d t`; what came is the pay, and the error is written along the doubt. This is Kalman temporal differences for a body without chance (Geist, Pietquin 2010, after Engel, Mannor, Meir 2005), and the weights are those of LSTD with a ridge. Ends of episodes are links like any other.

* The reach: `fit`, `put_together`, `cheapest`, `reach`. One pass puts a claim over any length together from its links, and its doubt is that of the cheapest way to do so.
* Errors: `far_error`, `adds` (they add), `life_left` (they don't even add over the way lived, if the key shows the acts left), `must_show`, `round` (without that no write can hold a steady pay).
* Doubt over length: `rate_doubt`, `place_doubt`, `ahead`, `honest`.
* A long life: `mends` (what all writes can mend), `lag` (a target that moves).

What it doesn't say: nothing here is about chance in where an act leads; that there is none is an assumption (`BamdpFarChance` has what goes wrong otherwise). `honest` asks for right keys, a fixed target and noise that is fresh at each act. Acts are given, not chosen; for that see `BamdpFarAct`, `BamdpFarPlain`, `BamdpFarLife`.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace Far
open Finset LifeList Gaussian

variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {d : ℕ → k → ℝ} {r : ℕ → ℝ}

/-- What the state tells after `t` acts. The act at `t` paid `r t`, and its key less the next one is `d t`. What came is `r t`, what was told is `d t · w`; the difference is written along the doubt. Its doubt is `cov v P0 d t`. -/
noncomputable def told (v : ℝ) (P0 : Matrix k k ℝ) (w0 : k → ℝ) (d : ℕ → k → ℝ) (r : ℕ → ℝ) : ℕ → k → ℝ
  | 0 => w0
  | t + 1 => told v P0 w0 d r t + (r t - d t ⬝ᵥ told v P0 w0 d r t) • Belief.gain v (cov v P0 d t) (d t)

/-! ### The state is one fit to the whole record -/

lemma inv_mulVec {P : Matrix k k ℝ} (hP : P.PosDef) (x : k → ℝ) : P⁻¹ *ᵥ P *ᵥ x = x := by
  rw [mulVec_mulVec, nonsing_inv_mul _ ((isUnit_iff_isUnit_det _).1 hP.isUnit), one_mulVec]

lemma mulVec_inv {P : Matrix k k ℝ} (hP : P.PosDef) (x : k → ℝ) : P *ᵥ P⁻¹ *ᵥ x = x := by
  rw [mulVec_mulVec, mul_nonsing_inv _ ((isUnit_iff_isUnit_det _).1 hP.isUnit), one_mulVec]

lemma outer (x y : k → ℝ) : vecMulVec x x *ᵥ y = (x ⬝ᵥ y) • x := by
  ext i; simp only [mulVec, dotProduct, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, sum_mul]; exact sum_congr rfl fun j _ => by ring

/-- What the record says, held as information. -/
lemma sure (hv : 0 < v) (hP : P0.PosDef) (y : k → ℝ) : ∀ n, (cov v P0 d n)⁻¹ *ᵥ y = P0⁻¹ *ᵥ y + v⁻¹ • ∑ t ∈ range n, (d t ⬝ᵥ y) • d t
  | 0 => by simp [cov]
  | n + 1 => by
    rw [cov, Belief.stepP_inv hv (cov_pos hv hP n), add_mulVec, sure hv hP y n, smul_mulVec, outer, sum_range_succ, smul_add, add_assoc]

lemma sure_form (hv : 0 < v) (hP : P0.PosDef) (y : k → ℝ) (n : ℕ) : y ⬝ᵥ (cov v P0 d n)⁻¹ *ᵥ y = y ⬝ᵥ P0⁻¹ *ᵥ y + v⁻¹ * ∑ t ∈ range n, (d t ⬝ᵥ y) ^ 2 := by
  rw [sure hv hP, dotProduct_add, dotProduct_smul, dotProduct_sum, smul_eq_mul]
  congr 2; exact sum_congr rfl fun t _ => by rw [dotProduct_smul, smul_eq_mul, dotProduct_comm y]; ring

/-- **The state is one fit to all that was lived**, whatever the pays are, noise or not. For any weights `θ`: what the state is off `θ` by is made of the first guess and of what `θ` leaves over at each link. The order of the links isn't in it. -/
theorem fit (hv : 0 < v) (hP : P0.PosDef) (θ : k → ℝ) : ∀ n, (cov v P0 d n)⁻¹ *ᵥ (told v P0 w0 d r n - θ) = P0⁻¹ *ᵥ (w0 - θ) + v⁻¹ • ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) • d t
  | 0 => by simp [cov, told]
  | n + 1 => by
    have hc := cov_pos (φ := d) hv hP n
    have hs := (Belief.spread_pos (φ := d n) hv hc).ne'
    set P := cov v P0 d n with hPd
    set w := told v P0 w0 d r n with hw
    have hg : (cov v P0 d (n + 1))⁻¹ *ᵥ Belief.gain v P (d n) = v⁻¹ • d n := by
      rw [cov, Belief.stepP_inv hv hc, Belief.gain, mulVec_smul, add_mulVec, inv_mulVec hc, smul_mulVec, outer, smul_smul]
      have : d n + (v⁻¹ * (d n ⬝ᵥ P *ᵥ d n)) • d n = (v⁻¹ * Belief.spread v P (d n)) • d n := by
        rw [Belief.spread, mul_add, inv_mul_cancel₀ hv.ne', add_smul, one_smul]
      rw [this, smul_smul]; congr 1; field_simp
    have e : told v P0 w0 d r (n + 1) - θ = (w - θ) + (r n - d n ⬝ᵥ w) • Belief.gain v P (d n) := by rw [told]; abel
    rw [e, mulVec_add, mulVec_smul, hg]
    have h2 : (cov v P0 d (n + 1))⁻¹ *ᵥ (w - θ) = P⁻¹ *ᵥ (w - θ) + v⁻¹ • ((d n ⬝ᵥ (w - θ)) • d n) := by
      rw [cov, Belief.stepP_inv hv hc, add_mulVec, smul_mulVec, outer]
    rw [h2, fit hv hP θ n, sum_range_succ, dotProduct_sub]
    ext i; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; ring

/-- **What was met on the way.** For any weights `θ`, all errors met, each in squares against what the state thought it might be off by, and what the state is off `θ` by at the end, make up what the first guess was off by and what `θ` itself leaves over. Nothing is asked of the pays. -/
theorem met (hv : 0 < v) (hP : P0.PosDef) (θ : k → ℝ) : ∀ n, ∑ t ∈ range n, (Belief.spread v (cov v P0 d t) (d t))⁻¹ * (r t - d t ⬝ᵥ told v P0 w0 d r t) ^ 2 + Belief.energy (cov v P0 d n) (told v P0 w0 d r n) θ = Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) ^ 2
  | 0 => by simp [cov, told]
  | n + 1 => by
    have h := Belief.bayes_step (φ := d n) hv (cov_pos (φ := d) hv hP n) (told v P0 w0 d r n) θ (r n)
    have ih := met hv hP θ n
    rw [sum_range_succ, sum_range_succ, cov, told]; linarith

/-! ### The doubt about a far claim -/

/-- Straight lines against doubt. -/
lemma young {P : Matrix k k ℝ} (hP : P.PosDef) (x y : k → ℝ) : 2 * (x ⬝ᵥ y) ≤ x ⬝ᵥ P *ᵥ x + y ⬝ᵥ P⁻¹ *ᵥ y := by
  have h := form_nonneg hP (x - P⁻¹ *ᵥ y)
  have s := symm_form hP x (P⁻¹ *ᵥ y)
  rw [mulVec_inv hP] at s
  rw [mulVec_sub, mulVec_inv hP, sub_dotProduct, dotProduct_sub, dotProduct_sub, s, dotProduct_comm (P⁻¹ *ᵥ y) y] at h
  linarith

lemma cauchy {P : Matrix k k ℝ} (hP : P.PosDef) (x y : k → ℝ) : (x ⬝ᵥ y) ^ 2 ≤ (x ⬝ᵥ P *ᵥ x) * (y ⬝ᵥ P⁻¹ *ᵥ y) := by
  have h := form_sq_le hP x (P⁻¹ *ᵥ y)
  rwa [mulVec_inv hP, dotProduct_comm (P⁻¹ *ᵥ y) y] at h

/-- **The doubt about any claim is that of the cheapest way to put it together from links lived.** Put `c` together from the links with weights `a`; what is left over is asked of the first guess. However it is done, the state's doubt at `c` is no more than the noise so gathered, and ... -/
theorem put_together (hv : 0 < v) (hP : P0.PosDef) (c : k → ℝ) (a : ℕ → ℝ) (n : ℕ) : c ⬝ᵥ cov v P0 d n *ᵥ c ≤ v * ∑ t ∈ range n, a t ^ 2 + (c - ∑ t ∈ range n, a t • d t) ⬝ᵥ P0 *ᵥ (c - ∑ t ∈ range n, a t • d t) := by
  have hc := cov_pos (φ := d) hv hP n
  set y := cov v P0 d n *ᵥ c with hy
  set e := c - ∑ t ∈ range n, a t • d t with he
  have h1 : y ⬝ᵥ (cov v P0 d n)⁻¹ *ᵥ y = c ⬝ᵥ y := by rw [hy, inv_mulVec hc, dotProduct_comm]
  have h2 : c ⬝ᵥ y = e ⬝ᵥ y + ∑ t ∈ range n, a t * (d t ⬝ᵥ y) := by
    have : c = e + ∑ t ∈ range n, a t • d t := by rw [he]; abel
    conv_lhs => rw [this]
    rw [add_dotProduct, sum_dotProduct]; congr 1; exact sum_congr rfl fun t _ => by rw [smul_dotProduct, smul_eq_mul]
  have h3 := young hP e y
  have h4 : ∑ t ∈ range n, 2 * (a t * (d t ⬝ᵥ y)) ≤ v * ∑ t ∈ range n, a t ^ 2 + v⁻¹ * ∑ t ∈ range n, (d t ⬝ᵥ y) ^ 2 := by
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun t _ => ?_
    have h5 : v * a t ^ 2 + v⁻¹ * (d t ⬝ᵥ y) ^ 2 - 2 * (a t * (d t ⬝ᵥ y)) = v⁻¹ * (v * a t - d t ⬝ᵥ y) ^ 2 := by field_simp; ring
    nlinarith [mul_nonneg (inv_nonneg.2 hv.le) (sq_nonneg (v * a t - d t ⬝ᵥ y))]
  rw [← mul_sum] at h4
  have h6 := sure_form (d := d) hv hP y n
  linarith

/-- ... for one way of doing it, it is just that. -/
theorem cheapest (hv : 0 < v) (hP : P0.PosDef) (c : k → ℝ) (n : ℕ) : ∃ a : ℕ → ℝ, c ⬝ᵥ cov v P0 d n *ᵥ c = v * ∑ t ∈ range n, a t ^ 2 + (c - ∑ t ∈ range n, a t • d t) ⬝ᵥ P0 *ᵥ (c - ∑ t ∈ range n, a t • d t) := by
  have hc := cov_pos (φ := d) hv hP n
  set y := cov v P0 d n *ᵥ c with hy
  refine ⟨fun t => v⁻¹ * (d t ⬝ᵥ y), ?_⟩
  have h1 : c = P0⁻¹ *ᵥ y + v⁻¹ • ∑ t ∈ range n, (d t ⬝ᵥ y) • d t := by rw [← sure hv hP, hy, inv_mulVec hc]
  have h2 : c - ∑ t ∈ range n, (v⁻¹ * (d t ⬝ᵥ y)) • d t = P0⁻¹ *ᵥ y := by
    conv_lhs => rw [h1]
    simp only [mul_smul, ← smul_sum]; abel
  have h3 := sure_form (d := d) hv hP y n
  have h4 : y ⬝ᵥ (cov v P0 d n)⁻¹ *ᵥ y = c ⬝ᵥ y := by rw [hy, inv_mulVec hc, dotProduct_comm]
  rw [h2, mulVec_inv hP, dotProduct_comm (P0⁻¹ *ᵥ y), ← h4, h3, add_comm]
  congr 1
  rw [mul_sum, mul_sum]; exact sum_congr rfl fun t _ => by field_simp

/-- **The reach.** One pass over a way of `n` links leaves the claim over the whole way in doubt by at most the noise of `n` pays, whatever was believed before, however the keys overlap. -/
theorem reach (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) : (∑ t ∈ range n, d t) ⬝ᵥ cov v P0 d n *ᵥ (∑ t ∈ range n, d t) ≤ n * v := by
  have h := put_together (d := d) hv hP (∑ t ∈ range n, d t) (fun _ => 1) n
  simpa [mul_comm] using h

/-- How far a claim can be off, whatever the pays were: the doubt there, times what the first guess was off by and what `θ` leaves over at the links, in squares. -/
theorem far_error (hv : 0 < v) (hP : P0.PosDef) (θ c : k → ℝ) (n : ℕ) : (c ⬝ᵥ (told v P0 w0 d r n - θ)) ^ 2 ≤ (c ⬝ᵥ cov v P0 d n *ᵥ c) * (Belief.energy P0 w0 θ + v⁻¹ * ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) ^ 2) := by
  have hc := cov_pos (φ := d) hv hP n
  refine (cauchy hc c _).trans (mul_le_mul_of_nonneg_left ?_ (form_nonneg hc c))
  have h := met (w0 := w0) (d := d) (r := r) hv hP θ n
  have h1 : 0 ≤ ∑ t ∈ range n, (Belief.spread v (cov v P0 d t) (d t))⁻¹ * (r t - d t ⬝ᵥ told v P0 w0 d r t) ^ 2 :=
    sum_nonneg fun t _ => mul_nonneg (inv_nonneg.2 (Belief.spread_pos hv (cov_pos hv hP t)).le) (sq_nonneg _)
  have h2 : Belief.energy (cov v P0 d n) (told v P0 w0 d r n) θ = (told v P0 w0 d r n - θ) ⬝ᵥ (cov v P0 d n)⁻¹ *ᵥ (told v P0 w0 d r n - θ) := by
    rw [Belief.energy, ← neg_sub (told v P0 w0 d r n) θ, mulVec_neg, neg_dotProduct_neg]
  linarith

/-- **Errors of links add, and are not multiplied.** If `θ` leaves at most `e` over at each link, the claim over the whole way is off by at most `√(n v B) + n e`, `B` for the first guess. -/
theorem adds {e : ℝ} (hv : 0 < v) (hP : P0.PosDef) (he : 0 ≤ e) (θ : k → ℝ) (n : ℕ) (h : ∀ t < n, |r t - d t ⬝ᵥ θ| ≤ e) :
    |(∑ t ∈ range n, d t) ⬝ᵥ (told v P0 w0 d r n - θ)| ≤ √(n * v * Belief.energy P0 w0 θ) + n * e := by
  have hB : 0 ≤ Belief.energy P0 w0 θ := by rw [Belief.energy]; exact form_nonneg hP.inv _
  have h1 : ∑ t ∈ range n, (r t - d t ⬝ᵥ θ) ^ 2 ≤ n * e ^ 2 := by
    calc _ ≤ ∑ _t ∈ range n, e ^ 2 := sum_le_sum fun t ht => sq_le_sq' (by linarith [(abs_le.1 (h t (mem_range.1 ht))).1]) (abs_le.1 (h t (mem_range.1 ht))).2
      _ = _ := by simp
  have h2 : ((∑ t ∈ range n, d t) ⬝ᵥ (told v P0 w0 d r n - θ)) ^ 2 ≤ n * v * Belief.energy P0 w0 θ + (n * e) ^ 2 := by
    refine (far_error hv hP θ _ n).trans ?_
    calc _ ≤ (n * v) * (Belief.energy P0 w0 θ + v⁻¹ * (n * e ^ 2)) := mul_le_mul (reach hv hP n) (by gcongr) (add_nonneg hB (mul_nonneg (inv_nonneg.2 hv.le) (sum_nonneg fun _ _ => sq_nonneg _))) (by positivity)
      _ = _ := by field_simp
  refine abs_le_of_sq_le_sq (h2.trans ?_) (by positivity)
  have h3 := Real.sq_sqrt (show 0 ≤ n * v * Belief.energy P0 w0 θ by positivity)
  nlinarith [mul_nonneg (Real.sqrt_nonneg (n * v * Belief.energy P0 w0 θ)) (show 0 ≤ (n:ℝ) * e by positivity)]

/-! ### Life left in the key -/

/-- What the state leaves over at the links it has seen has, along every direction `y` of the keys, nothing left but what the first guess holds back. -/
theorem left_over (hv : 0 < v) (hP : P0.PosDef) (y : k → ℝ) (n : ℕ) : ∑ t ∈ range n, (d t ⬝ᵥ y) * (r t - d t ⬝ᵥ told v P0 w0 d r n) = v * (y ⬝ᵥ P0⁻¹ *ᵥ (told v P0 w0 d r n - w0)) := by
  have h := congrArg (y ⬝ᵥ ·) (fit (w0 := w0) (d := d) (r := r) hv hP (told v P0 w0 d r n) n)
  simp only [sub_self, mulVec_zero, dotProduct_zero, dotProduct_add, dotProduct_smul, dotProduct_sum, smul_eq_mul] at h
  have e1 : y ⬝ᵥ P0⁻¹ *ᵥ (w0 - told v P0 w0 d r n) = -(y ⬝ᵥ P0⁻¹ *ᵥ (told v P0 w0 d r n - w0)) := by rw [← neg_sub, mulVec_neg, dotProduct_neg]
  have e2 : ∑ t ∈ range n, (d t ⬝ᵥ y) * (r t - d t ⬝ᵥ told v P0 w0 d r n) = ∑ t ∈ range n, (r t - d t ⬝ᵥ told v P0 w0 d r n) * (y ⬝ᵥ d t) := sum_congr rfl fun t _ => by rw [dotProduct_comm y]; ring
  rw [e1] at h
  rw [e2]
  have : v⁻¹ * ∑ t ∈ range n, (r t - d t ⬝ᵥ told v P0 w0 d r n) * (y ⬝ᵥ d t) = y ⬝ᵥ P0⁻¹ *ᵥ (told v P0 w0 d r n - w0) := by linarith
  rw [← this]; field_simp

/-- **If the key shows the acts left, errors don't add**, however badly the keys fit. Let some direction `y` of the keys fall by 1 at every act. Then the claim over the whole way is all the pay that came, but for what the first guess holds back. No link need be right. -/
theorem life_left (hv : 0 < v) (hP : P0.PosDef) {y : k → ℝ} {n : ℕ} (hy : ∀ t < n, d t ⬝ᵥ y = 1) :
    ∑ t ∈ range n, r t - (∑ t ∈ range n, d t) ⬝ᵥ told v P0 w0 d r n = v * (y ⬝ᵥ P0⁻¹ *ᵥ (told v P0 w0 d r n - w0)) := by
  rw [← left_over hv hP, sum_dotProduct, ← sum_sub_distrib]
  exact sum_congr rfl fun t ht => by rw [hy t (mem_range.1 ht), one_mul]

/-- What no key shows is not told: pays that differ by `ρ`, at right angles to all links, leave the same state. -/
theorem not_told (hv : 0 < v) (hP : P0.PosDef) {ρ : ℕ → ℝ} {n : ℕ} (h : ∑ t ∈ range n, ρ t • d t = 0) : told v P0 w0 d (fun t => r t + ρ t) n = told v P0 w0 d r n := by
  have hc := cov_pos (φ := d) hv hP n
  have h1 := fit (w0 := w0) (d := d) (r := r) hv hP 0 n
  have h2 := fit (w0 := w0) (d := d) (r := fun t => r t + ρ t) hv hP 0 n
  have e : ∑ t ∈ range n, (r t + ρ t - d t ⬝ᵥ (0 : k → ℝ)) • d t = ∑ t ∈ range n, (r t - d t ⬝ᵥ (0 : k → ℝ)) • d t := by
    rw [← sub_eq_zero, ← sum_sub_distrib, ← h]; exact sum_congr rfl fun t _ => by rw [← sub_smul]; congr 1; ring
  simp only [e] at h2
  have h3 := congrArg (cov v P0 d n *ᵥ ·) (h2.trans h1.symm)
  simpa only [mulVec_inv hc, sub_zero] using h3

/-- **It must be there.** Either the keys hold such a direction, or there are pays which the state doesn't see at all and whose sum over the way is not 0. -/
theorem must_show (n : ℕ) : (∃ y : k → ℝ, ∀ t < n, d t ⬝ᵥ y = 1) ∨ ∃ ρ : ℕ → ℝ, ∑ t ∈ range n, ρ t • d t = 0 ∧ ∑ t ∈ range n, ρ t = 1 := by
  by_cases h : ∃ y : k → ℝ, ∀ t < n, d t ⬝ᵥ y = 1
  · exact .inl h
  right
  let F : (k → ℝ) →ₗ[ℝ] (Fin n → ℝ) := Matrix.mulVecLin (fun (t : Fin n) i => d t i)
  have h1 : (fun _ => 1 : Fin n → ℝ) ∉ LinearMap.range F := fun ⟨y, hy⟩ => h ⟨y, fun t ht => congrFun hy ⟨t, ht⟩⟩
  obtain ⟨f, hf, hle⟩ := Submodule.exists_le_ker_of_notMem h1
  let s : ℝ := f fun _ => 1
  have hs : s ≠ 0 := hf
  have hsum : ∀ x : Fin n → ℝ, f x = ∑ t, x t * f (Pi.single t 1) := fun x => by
    conv_lhs => rw [← Finset.univ_sum_single x]
    rw [map_sum]; exact sum_congr rfl fun t _ => by rw [← smul_eq_mul, ← map_smul, ← Pi.single_smul, smul_eq_mul, mul_one]
  let ρ : ℕ → ℝ := fun t => if ht : t < n then s⁻¹ * f (Pi.single ⟨t, ht⟩ 1) else 0
  have hρ : ∀ t : Fin n, ρ t = s⁻¹ * f (Pi.single t 1) := fun t => by simp [ρ]
  refine ⟨ρ, ?_, ?_⟩
  · rw [← Fin.sum_univ_eq_sum_range (fun t => ρ t • d t)]
    ext i
    have h2 : f (F (Pi.single i 1)) = 0 := hle ⟨_, rfl⟩
    rw [hsum] at h2
    have h3 : ∀ t : Fin n, F (Pi.single i 1) t = d t i := fun t => by change (fun j => d t j) ⬝ᵥ Pi.single i 1 = _; rw [dotProduct_single, mul_one]
    simp only [h3] at h2
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply, hρ]
    calc _ = s⁻¹ * ∑ t : Fin n, d t i * f (Pi.single t 1) := by rw [mul_sum]; exact sum_congr rfl fun t _ => by ring
      _ = 0 := by rw [h2, mul_zero]
  · rw [← Fin.sum_univ_eq_sum_range ρ]
    simp only [hρ, ← mul_sum]
    have : ∑ t : Fin n, f (Pi.single t 1) = s := by change _ = f _; rw [hsum]; simp
    rw [this, inv_mul_cancel₀ hs]

/-- **Claims over places alone can't hold a steady pay, whatever writes them.** Once a way has come back to the key it began at, the errors along it sum to all the pay of the round, for every weights `w`. -/
theorem round (x : ℕ → k → ℝ) (w : k → ℝ) {i n : ℕ} (back : x (i + n) = x i) : ∑ t ∈ range n, (r (i + t) - (x (i + t) - x (i + t + 1)) ⬝ᵥ w) = ∑ t ∈ range n, r (i + t) := by
  have h : ∑ t ∈ range n, (x (i + t) - x (i + t + 1)) = 0 := by
    have := sum_range_sub' (fun t => x (i + t)) n
    simpa only [add_zero, back, sub_self, ← add_assoc] using this
  rw [sum_sub_distrib, ← sum_dotProduct, h, zero_dotProduct, sub_zero]

/-! ### How doubt goes with length -/

/-- **The doubt about the mean pay.** Links of `n` acts which add up to `n` times `c`, as when the way comes back to its place with `n` acts less to live. Then the doubt at `c` is at most `v / n`. -/
theorem rate_doubt (hv : 0 < v) (hP : P0.PosDef) {n : ℕ} (hn : 0 < n) {c : k → ℝ} (h : ∑ t ∈ range n, d t = (n : ℝ) • c) : c ⬝ᵥ cov v P0 d n *ᵥ c ≤ v / n := by
  have hn' : (0:ℝ) < n := Nat.cast_pos.2 hn
  have h1 := reach (d := d) hv hP n
  rw [h, mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul, smul_eq_mul] at h1
  rw [le_div_iff₀ hn']; nlinarith

lemma sum_rounds (F : ℕ → ℝ) (L : ℕ) : ∀ m : ℕ, ∑ t ∈ range (m * L), F (t % L) = m * ∑ t ∈ range L, F t
  | 0 => by simp
  | m + 1 => by
    rw [Nat.succ_mul, sum_range_add, sum_rounds F L m]
    have : ∑ t ∈ range L, F ((m * L + t) % L) = ∑ t ∈ range L, F t := sum_congr rfl fun t ht => by
      rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt (mem_range.1 ht)]
    rw [this]; push_cast; ring

/-- **The doubt about places, beside the mean pay.** `m` rounds of a loop of `L` links. What a place is worth above one `g` acts on, the mean pay for `g` acts taken off, is in doubt by at most `v g (1 - g / L) / m`: at most `v L / 4` over the rounds gone. -/
theorem place_doubt (hv : 0 < v) (hP : P0.PosDef) {L m g : ℕ} (hL : 0 < L) (hm : 0 < m) (hg : g ≤ L) (δ : ℕ → k → ℝ) (loop : ∀ t, d t = δ (t % L)) :
    let c := ∑ t ∈ range g, δ t - ((g:ℝ) / L) • ∑ t ∈ range L, δ t
    c ⬝ᵥ cov v P0 d (m * L) *ᵥ c ≤ v * (g * (1 - g / L)) / m := by
  intro c
  have hL' : (L:ℝ) ≠ 0 := (Nat.cast_pos.2 hL).ne'
  have hm' : (m:ℝ) ≠ 0 := (Nat.cast_pos.2 hm).ne'
  let b : ℕ → ℝ := fun t => (if t < g then 1 else 0) - g / L
  have cut : ∀ F : ℕ → ℝ, ∑ t ∈ range L, (if t < g then F t else 0) = ∑ t ∈ range g, F t := fun F => by
    rw [← sum_filter]; congr 1; ext t; simp only [mem_filter, mem_range]; omega
  have h := put_together (d := d) hv hP c (fun t => (m:ℝ)⁻¹ * b (t % L)) (m * L)
  have e1 : ∑ t ∈ range (m * L), ((m:ℝ)⁻¹ * b (t % L)) • d t = c := by
    ext i
    simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, loop]
    rw [sum_rounds (fun t => (m:ℝ)⁻¹ * b t * δ t i) L m, mul_sum]
    simp only [c, Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
    rw [← cut fun t => δ t i, mul_sum, ← sum_sub_distrib]
    refine sum_congr rfl fun t _ => ?_
    simp only [b]; split_ifs
    · field_simp
    · field_simp; ring
  have e2 : ∑ t ∈ range (m * L), ((m:ℝ)⁻¹ * b (t % L)) ^ 2 = g * (1 - g / L) / m := by
    rw [sum_rounds (fun t => ((m:ℝ)⁻¹ * b t) ^ 2) L m]
    have : ∑ t ∈ range L, ((m:ℝ)⁻¹ * b t) ^ 2 = (m:ℝ)⁻¹ ^ 2 * (∑ t ∈ range L, ((if t < g then (1 - 2 * ((g:ℝ) / L)) else 0) + ((g:ℝ) / L) ^ 2)) := by
      rw [mul_sum]; refine sum_congr rfl fun t _ => ?_
      simp only [b]; split_ifs <;> ring
    rw [this, sum_add_distrib, cut fun _ => 1 - 2 * ((g:ℝ) / L)]
    simp only [sum_const, card_range, nsmul_eq_mul]; field_simp; ring
  rw [e1, e2] at h
  simp only [sub_self, zero_dotProduct, add_zero] at h
  rwa [mul_div_assoc]

/-- **Doubt ahead grows as the length**, and by no more than `n` acts lived can take from it: a claim over `m` acts to come is in doubt by at least `m² / (n / v + what was known before)`. Nobody has to set how far to look. -/
theorem ahead (hv : 0 < v) (hP : P0.PosDef) {y c : k → ℝ} {n : ℕ} {m : ℝ} (hy : ∀ t < n, d t ⬝ᵥ y = 1) (hc : c ⬝ᵥ y = m) : m ^ 2 ≤ (c ⬝ᵥ cov v P0 d n *ᵥ c) * (y ⬝ᵥ P0⁻¹ *ᵥ y + n / v) := by
  have h := cauchy (cov_pos (φ := d) hv hP n) c y
  rw [hc, sure_form hv hP] at h
  have e : ∑ t ∈ range n, (d t ⬝ᵥ y) ^ 2 = n := by rw [sum_congr rfl fun t ht => by rw [hy t (mem_range.1 ht), one_pow]]; simp
  rwa [e, inv_mul_eq_div] at h

/-- **The doubt is honest where its premises hold**: noise of size `v` on each pay, each its own, keys that don't foretell it, right weights. Then the mean square error of the claim over a way just gone is the doubt there, and so at most `n v`. -/
theorem honest {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {z : ℕ → E} {D : k → E} {g : ℕ → k → ℝ} (hv : 0 < v) (hP : P0.PosDef) (hD : WriteRule.Doubt P0 D) (hz : WriteRule.Noise v z D) (hg : ∀ t, g t = Belief.gain v (cov v P0 d t) (d t)) (n : ℕ) :
    ‖WriteRule.ask (∑ t ∈ range n, d t) (WriteRule.wrong d g z D n)‖ ^ 2 ≤ n * v := by
  have carry : ∀ t, WriteRule.Doubt (cov v P0 d t) (WriteRule.wrong d g z D t) := fun t => by
    induction t with
    | zero => exact hD
    | succ t ih => exact WriteRule.doubt_step (Belief.spread_pos hv (cov_pos hv hP t)).ne' hz ih (hg t)
  rw [← real_inner_self_eq_norm_sq, WriteRule.doubt_sq (carry n)]
  exact reach hv hP n

/-! ### A steady world, and one that moves -/

/-- **What all writes of a life mend.** The shares of the errors that the writes mend, summed over the life, are at most what the record has taken from the doubt: `p` times a logarithm for `p` directions, however long the life. -/
theorem mends (hv : 0 < v) (hP : P0.PosDef) (n : ℕ) : ∑ t ∈ range n, (d t ⬝ᵥ cov v P0 d t *ᵥ d t) / Belief.spread v (cov v P0 d t) (d t) ≤ Real.log P0.det - Real.log (cov v P0 d n).det := by
  rw [← bits hv hP]
  refine sum_le_sum fun t _ => ?_
  have h0 := form_nonneg (cov_pos (φ := d) hv hP t) (d t)
  set q := d t ⬝ᵥ cov v P0 d t *ᵥ d t
  have h1 := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + q / v by positivity)
  have e : q / Belief.spread v (cov v P0 d t) (d t) = 1 - (1 + q / v)⁻¹ := by
    have : v + q ≠ 0 := by positivity
    change q / (v + q) = _; field_simp; ring
  rw [e]; exact h1

/-- **If the right weights move, the state lags**, the more the longer it lived. One key, a target that rises by `e` an act, begun at the truth: after `n` acts the claim is at most half of the way. So a state that is to follow must be told that the world moves; nothing in one fit to the whole record does it. -/
theorem lag {e : ℝ} (he : 0 ≤ e) (hv : 0 < v) {P0 : Matrix Unit Unit ℝ} (hP : P0.PosDef) (n : ℕ) : told v P0 0 (fun _ _ => 1) (fun t => e * t) n () ≤ e * n / 2 := by
  have h := congrFun (fit (w0 := 0) (d := fun _ (_ : Unit) => (1:ℝ)) (r := fun t => e * t) hv hP 0 n) ()
  have hs := congrFun (sure (d := fun _ (_ : Unit) => (1:ℝ)) hv hP (told v P0 0 (fun _ _ => 1) (fun t => e * t) n) n) ()
  set w := told v P0 0 (fun _ _ => 1) (fun t => e * t) n with hw
  have hp : 0 < P0⁻¹ () () := hP.inv.diag_pos
  simp only [sub_zero] at h
  rw [hs] at h
  simp only [mulVec, dotProduct, Finset.univ_unique, sum_singleton, Pi.add_apply, Pi.smul_apply, Finset.sum_apply, smul_eq_mul, mul_one, one_mul, Pi.zero_apply, mul_zero, sub_zero, zero_add, sum_const, card_range, nsmul_eq_mul, PUnit.default_eq_unit, ← mul_sum] at h
  have h : P0⁻¹ () () * w () + v⁻¹ * (n * w ()) = v⁻¹ * (e * ∑ t ∈ range n, (t:ℝ)) := by simpa using h
  have g : (∑ t ∈ range n, (t:ℝ)) ≤ n * n / 2 := by
    have : ∀ n : ℕ, (∑ t ∈ range n, (t:ℝ)) = n * (n - 1) / 2 := fun n => by induction n with
      | zero => simp
      | succ n ih => rw [sum_range_succ, ih]; push_cast; ring
    rw [this]; nlinarith [Nat.cast_nonneg (α := ℝ) n]
  by_contra hlt
  push Not at hlt
  have h0 : 0 ≤ e * n / 2 := by positivity
  have h1 : 0 < P0⁻¹ () () * w () := mul_pos hp (h0.trans_lt hlt)
  have h2 : v⁻¹ * (n * w ()) < v⁻¹ * (e * ∑ t ∈ range n, (t:ℝ)) := by linarith
  have h3 := lt_of_mul_lt_mul_left h2 (inv_nonneg.2 hv.le)
  nlinarith [mul_le_mul_of_nonneg_left g he, mul_le_mul_of_nonneg_left hlt.le (Nat.cast_nonneg (α := ℝ) n)]

end Far
end Bamdp

#print axioms Bamdp.Far.fit
#print axioms Bamdp.Far.met
#print axioms Bamdp.Far.put_together
#print axioms Bamdp.Far.cheapest
#print axioms Bamdp.Far.reach
#print axioms Bamdp.Far.far_error
#print axioms Bamdp.Far.adds
#print axioms Bamdp.Far.left_over
#print axioms Bamdp.Far.life_left
#print axioms Bamdp.Far.not_told
#print axioms Bamdp.Far.must_show
#print axioms Bamdp.Far.round
#print axioms Bamdp.Far.rate_doubt
#print axioms Bamdp.Far.place_doubt
#print axioms Bamdp.Far.ahead
#print axioms Bamdp.Far.honest
#print axioms Bamdp.Far.mends
#print axioms Bamdp.Far.lag
