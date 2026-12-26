import BamdpFarPlain
import BamdpFarChance
import BamdpFarLife
import BamdpReread

/-!
Checks on `BamdpFar*` and `BamdpReread` by an independent reader. No chance in the body unless said.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace FarChecks
open Finset LifeList Far Reread

/-! ### What `plain_life` compares -/

/-- `best` in term 1 of `plain_life` cancels: whatever `X` stands in its place, the bound with `X` on both sides says only that the claims at the starts, in sum, exceed the pay by at most `M`. -/
theorem best_cancels {S : Type*} (X : ℕ → S → ℝ) (h0 : ∀ s, X 0 s = 0) (T E : ℕ) (s : ℕ → S) (claim : ℕ → ℝ) (paid M : ℝ) :
    X (E * T) (s 0) - paid ≤ ∑ j ∈ range E, (X ((E - j) * T) (s j) - X ((E - (j + 1)) * T) (s (j + 1)) - claim j) + M ↔ ∑ j ∈ range E, claim j - paid ≤ M := by
  have := sum_range_sub' (fun j => X ((E - j) * T) (s j)) E
  simp only [Nat.sub_zero, Nat.sub_self, Nat.zero_mul, h0, sub_zero] at this
  rw [sum_sub_distrib, this]
  constructor <;> intro h <;> linarith

section Fits
variable {k : Type*} [Fintype k] [DecidableEq k] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {d : ℕ → k → ℝ} {r : ℕ → ℝ}

/-- `B` is never less than the square of what any first claim is off by. So the second term of `plain_life`, with `v n = κ G`, is at least `2 √G` times the largest first error. -/
theorem first_error (hP : P0.PosDef) {κ : ℝ} (c θ : k → ℝ) (hc : c ⬝ᵥ P0 *ᵥ c ≤ κ) : (c ⬝ᵥ (θ - w0)) ^ 2 ≤ κ * Belief.energy P0 w0 θ :=
  (cauchy hP c _).trans (mul_le_mul_of_nonneg_right hc (energy_pos hP _ _))

theorem second_term {κ G : ℝ} {n : ℕ} (hP : P0.PosDef) (hv : 0 < v) (hκ : 0 ≤ κ) (hn : n * v = κ * G) (c θ : k → ℝ) (hc : c ⬝ᵥ P0 *ᵥ c ≤ κ) {R : ℝ} (hR : 0 ≤ R) :
    2 * √G * |c ⬝ᵥ (θ - w0)| ≤ √(Belief.energy P0 w0 θ + v⁻¹ * R) * (√(n * v) + √(κ * G)) := by
  have hB : 0 ≤ Belief.energy P0 w0 θ := energy_pos hP _ _
  have h1 : √κ * √(Belief.energy P0 w0 θ) ≥ |c ⬝ᵥ (θ - w0)| := by
    rw [← Real.sqrt_mul hκ]; exact Real.abs_le_sqrt (first_error hP c θ hc)
  have h2 : √(Belief.energy P0 w0 θ) ≤ √(Belief.energy P0 w0 θ + v⁻¹ * R) := Real.sqrt_le_sqrt (le_add_of_nonneg_right (by positivity))
  rw [hn, Real.sqrt_mul hκ]
  have a := Real.sqrt_nonneg κ
  have b := Real.sqrt_nonneg G
  calc 2 * √G * |c ⬝ᵥ (θ - w0)| ≤ 2 * √G * (√κ * √(Belief.energy P0 w0 θ)) := by gcongr
    _ ≤ 2 * √G * (√κ * √(Belief.energy P0 w0 θ + v⁻¹ * R)) := by gcongr
    _ = _ := by ring

/-- One stream, the claim over the rest of the life read from the share of the life left, a key of size at most 1. With `v = κ G / n` a whole life moves the claim only `1 / (1 + G)` of the way from the first guess to what the life paid. -/
theorem clock {κ G : ℝ} {n : ℕ} (hn : 0 < n) (hκ : 0 < κ) (hG : 0 < G) (w0 : Unit → ℝ) :
    told (κ * G / n) (κ • (1 : Matrix Unit Unit ℝ)) w0 (fun _ _ => 1 / (n:ℝ)) r n () = (∑ t ∈ range n, r t + G * w0 ()) / (1 + G) := by
  have hn' : (0:ℝ) < n := Nat.cast_pos.2 hn
  have hP : (κ • (1 : Matrix Unit Unit ℝ)).PosDef := PosDef.one.smul hκ
  have h := life_left (v := κ * G / n) (w0 := w0) (d := fun _ _ => 1 / (n:ℝ)) (r := r) (n := n) (by positivity) hP (y := fun _ => (n:ℝ)) (fun t _ => by simp [dotProduct]; field_simp)
  have hi : (κ • (1 : Matrix Unit Unit ℝ))⁻¹ = κ⁻¹ • 1 := by
    refine Matrix.inv_eq_left_inv ?_
    rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, inv_mul_cancel₀ hκ.ne', one_smul, Matrix.one_mul]
  rw [hi] at h
  set w := told (κ * G / n) (κ • (1 : Matrix Unit Unit ℝ)) w0 (fun _ _ => 1 / (n:ℝ)) r n
  simp [dotProduct, smul_mulVec] at h
  have h3 : ∑ t ∈ range n, r t - w () = G * (w () - w0 ()) := by field_simp at h ⊢; linarith
  rw [eq_div_iff (by positivity)]; linarith
end Fits

/-! ### `life` -/

/-- What `clear` in `FarLife.life` asks: noise and misfit under `Δ / (2 √room)`, whatever `u` and `v` are. -/
theorem clear_needs {u v B room νζ ζ Δ : ℝ} (hv : 0 < v) (hu : 0 < u) (hB : 0 ≤ B) (hr : 0 ≤ room) (hζ : 0 ≤ ζ) (h : 2 * (√(u * (B + v⁻¹ * (room / Real.log (1 + u / v) * νζ ^ 2))) + ζ) < Δ) : 4 * room * νζ ^ 2 < Δ ^ 2 := by
  have hx : 0 < u / v := div_pos hu hv
  have hl : 0 < Real.log (1 + u / v) := Real.log_pos (by linarith)
  have hl2 : Real.log (1 + u / v) ≤ u / v := by have := Real.log_le_sub_one_of_pos (show 0 < 1 + u / v by linarith); linarith
  have h1 : room * νζ ^ 2 ≤ u * (B + v⁻¹ * (room / Real.log (1 + u / v) * νζ ^ 2)) := by
    have e : u * (v⁻¹ * (room / Real.log (1 + u / v) * νζ ^ 2)) = room * νζ ^ 2 * (u / v / Real.log (1 + u / v)) := by field_simp
    have : 1 ≤ u / v / Real.log (1 + u / v) := (one_le_div hl).2 hl2
    have h2 : 0 ≤ room * νζ ^ 2 := by positivity
    rw [mul_add, e]; nlinarith [mul_nonneg hu.le hB]
  have h2 : 2 * √(room * νζ ^ 2) < Δ := by have := Real.sqrt_le_sqrt h1; linarith
  have h3 := Real.sq_sqrt (show 0 ≤ room * νζ ^ 2 by positivity)
  nlinarith [Real.sqrt_nonneg (room * νζ ^ 2)]

/-! ### Ways that don't cross -/

/-- On a way lived to its end the facts link by link and the facts as pay to come are the same facts: weights agree with all of the first iff with all of the second. So where links can be fitted, a difference fit and a fit to returns (traces that don't fade) allow the same weights, at every key, lived or not. -/
theorem same_facts {k : Type*} [Fintype k] (x : ℕ → k → ℝ) (r : ℕ → ℝ) (w : k → ℝ) {n : ℕ} (hx : x n = 0) :
    (∀ t < n, (x t - x (t + 1)) ⬝ᵥ w = r t) ↔ ∀ t < n, x t ⬝ᵥ w = ∑ s ∈ Ico t n, r s := by
  constructor
  · intro h t ht
    have := FarChance.coloured (x := x) (r := r) (n := n) (η := fun _ => 0) (w := w) (fun t ht => by rw [h t ht]; ring) hx rfl t ht.le
    linarith
  · intro h t ht
    rw [sub_dotProduct, h t ht, sum_eq_sum_Ico_succ_bot ht]
    rcases Nat.lt_or_ge (t + 1) n with g | g
    · rw [h _ g]; ring
    · rw [show t + 1 = n by omega, hx]; simp

/-! ### Links read again with today's act -/

section Again
variable {k A : Type*} [Fintype k] [DecidableEq k] [Fintype A] [Nonempty A] {v : ℝ} {P0 : Matrix k k ℝ} {w0 : k → ℝ} {x : ℕ → k → ℝ} {y : ℕ → A → k → ℝ} {r : ℕ → ℝ} {n : ℕ}

/-- **Reading again takes the state's old mistakes out of `R`.** What the best fit leaves over of all facts is bounded by the first guess and the misfit `ζ` of right weights alone, whichever acts were taken. Any keys. -/
theorem mistakes_gone (hv : 0 < v) {w θ : k → ℝ} {ζ : ℝ} (hP : P0.PosDef) (least : ∀ u, left v P0 w0 x y r n w ≤ left v P0 w0 x y r n u) (right : ∀ t < n, |r t + ahead' y θ t - x t ⬝ᵥ θ| ≤ ζ) :
    ∑ t ∈ range n, (r t + ahead' y w t - x t ⬝ᵥ w) ^ 2 ≤ v * Belief.energy P0 w0 θ + n * ζ ^ 2 := by
  have h := least θ
  unfold left at h
  have h1 := energy_pos hP w0 w
  have h2 : ∑ t ∈ range n, (r t + ahead' y θ t - x t ⬝ᵥ θ) ^ 2 ≤ n * ζ ^ 2 := by
    calc _ ≤ ∑ _t ∈ range n, ζ ^ 2 := sum_le_sum fun t ht => sq_le_sq' (by linarith [(abs_le.1 (right t (mem_range.1 ht))).1]) (abs_le.1 (right t (mem_range.1 ht))).2
      _ = _ := by simp
  have h3 : v⁻¹ * ∑ t ∈ range n, (r t + ahead' y w t - x t ⬝ᵥ w) ^ 2 ≤ Belief.energy P0 w0 θ + v⁻¹ * (n * ζ ^ 2) := by
    have := mul_le_mul_of_nonneg_left h2 (inv_nonneg.2 hv.le); linarith
  have h4 := mul_le_mul_of_nonneg_left h3 hv.le
  rw [← mul_assoc, mul_inv_cancel₀ hv.ne', one_mul, mul_add, ← mul_assoc, mul_inv_cancel₀ hv.ne', one_mul] at h4
  exact h4

/-- **A stretch in which every link is one of the record's loses next to nothing**, if the claim at its start isn't too low. `i t` is the place of its link `t` in the record, `V t` the claim there. No term for old mistakes, any keys. -/
theorem nothing_new (hv : 0 < v) (hP : P0.PosDef) {w θ : k → ℝ} (least : ∀ u, left v P0 w0 x y r n w ≤ left v P0 w0 x y r n u) (right : ∀ t < n, r t + ahead' y θ t = x t ⬝ᵥ θ)
    {T : ℕ} (i : ℕ → ℕ) (inj : Set.InjOn i (range T)) (old : ∀ t < T, i t < n) (V : ℕ → ℝ) (here : ∀ t < T, V t = x (i t) ⬝ᵥ w) (next : ∀ t < T, V (t + 1) = ahead' y w (i t)) (last : V T = 0) {worth : ℝ} (high : worth ≤ V 0) :
    worth - ∑ t ∈ range T, r (i t) ≤ √(T * (v * Belief.energy P0 w0 θ)) := by
  have h1 := mistakes_gone (ζ := 0) hv hP least fun t ht => by rw [right t ht]; simp
  have tele : ∑ t ∈ range T, (r (i t) + ahead' y w (i t) - x (i t) ⬝ᵥ w) = ∑ t ∈ range T, r (i t) - V 0 := by
    have := sum_range_sub V T
    rw [last] at this
    rw [sum_congr rfl fun t ht => show r (i t) + ahead' y w (i t) - x (i t) ⬝ᵥ w = r (i t) + (V (t + 1) - V t) by rw [here t (mem_range.1 ht), next t (mem_range.1 ht)]; ring, sum_add_distrib, this]; ring
  have h2 : ∑ t ∈ range T, (r (i t) + ahead' y w (i t) - x (i t) ⬝ᵥ w) ^ 2 ≤ v * Belief.energy P0 w0 θ := by
    have h3 : ∑ t ∈ range T, (r (i t) + ahead' y w (i t) - x (i t) ⬝ᵥ w) ^ 2 = ∑ s ∈ (range T).image i, (r s + ahead' y w s - x s ⬝ᵥ w) ^ 2 := (sum_image (f := fun s => (r s + ahead' y w s - x s ⬝ᵥ w) ^ 2) fun a ha b hb e => inj ha hb e).symm
    rw [h3]
    refine (sum_le_sum_of_subset_of_nonneg (fun s hs => ?_) fun _ _ _ => sq_nonneg _).trans (h1.trans (by simp))
    obtain ⟨t, ht, rfl⟩ := mem_image.1 hs
    exact mem_range.2 (old t (mem_range.1 ht))
  have h4 : (∑ t ∈ range T, (r (i t) + ahead' y w (i t) - x (i t) ⬝ᵥ w)) ^ 2 ≤ T * (v * Belief.energy P0 w0 θ) := by
    have := sum_mul_sq_le_sq_mul_sq (range T) (fun _ => (1:ℝ)) fun t => r (i t) + ahead' y w (i t) - x (i t) ⬝ᵥ w
    simp only [one_mul, one_pow, sum_const, card_range, nsmul_eq_mul, mul_one] at this
    exact this.trans (mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg _))
  have h5 := (abs_le.1 (Real.abs_le_sqrt h4)).1
  rw [tele] at h5; linarith

lemma apart {t : ℕ} (hy : (∀ b, ∃ c, y t b = Pi.single c 1) ∨ ∀ b, y t b = 0) (w θ : k → ℝ) : ahead' y (w ⊔ θ) t = max (ahead' y w t) (ahead' y θ t) := by
  have e : ∀ b, y t b ⬝ᵥ (w ⊔ θ) = max (y t b ⬝ᵥ w) (y t b ⬝ᵥ θ) := fun b => by
    rcases hy with h | h
    · obtain ⟨c, hc⟩ := h b; simp [hc]
    · simp [h b]
  refine le_antisymm (sup'_le univ_nonempty _ fun b _ => ?_) (max_le (sup'_le univ_nonempty _ fun b _ => ?_) (sup'_le univ_nonempty _ fun b _ => ?_))
  · rw [e]; exact max_le_max (le_top (fun b => y t b ⬝ᵥ w) b) (le_top (fun b => y t b ⬝ᵥ θ) b)
  · exact (le_max_left _ _).trans ((e b).symm.le.trans (le_top (fun b => y t b ⬝ᵥ (w ⊔ θ)) b))
  · exact (le_max_right _ _).trans ((e b).symm.le.trans (le_top (fun b => y t b ⬝ᵥ (w ⊔ θ)) b))

lemma max_closer (a b c : ℝ) : (max a c - max b c) ^ 2 ≤ (a - b) ^ 2 :=
  sq_le_sq.2 (abs_max_sub_max_le_abs a b c)

/-- **With reading again, high claims stay high**, where each act at each place has a key of its own and the doubt at birth is each key's own. Whatever was lived and whatever `v > 0`, no claim of the best fit is under the truth `θ`. `FarAct.stale` can't happen there. At an end nothing is read (`y t b = 0`). -/
theorem high_stays (hv : 0 < v) {p : k → ℝ} (hp : ∀ c, 0 < p c) {w θ : k → ℝ} (high : θ ≤ w0) (c : ℕ → k) (hx : ∀ t < n, x t = Pi.single (c t) 1) (hy : ∀ t < n, (∀ b, ∃ c, y t b = Pi.single c 1) ∨ ∀ b, y t b = 0)
    (right : ∀ t < n, r t + ahead' y θ t = x t ⬝ᵥ θ) (least : ∀ u, left v (diagonal p) w0 x y r n w ≤ left v (diagonal p) w0 x y r n u) : θ ≤ w := by
  have en : ∀ u, Belief.energy (diagonal p) w0 u = ∑ c, (p c)⁻¹ * (u c - w0 c) ^ 2 := fun u => by
    have : (diagonal p)⁻¹ = diagonal fun c => (p c)⁻¹ := by
      refine Matrix.inv_eq_left_inv ?_
      rw [diagonal_mul_diagonal, ← diagonal_one]; congr 1; funext c; exact inv_mul_cancel₀ (hp c).ne'
    rw [Belief.energy, this, dotProduct]
    exact sum_congr rfl fun c _ => by rw [mulVec_diagonal, Pi.sub_apply]; ring
  have links : ∑ t ∈ range n, (r t + ahead' y (w ⊔ θ) t - x t ⬝ᵥ (w ⊔ θ)) ^ 2 ≤ ∑ t ∈ range n, (r t + ahead' y w t - x t ⬝ᵥ w) ^ 2 := sum_le_sum fun t ht => by
    have ht := mem_range.1 ht
    have h1 := right t ht
    have h2 : x t ⬝ᵥ (w ⊔ θ) = max (x t ⬝ᵥ w) (x t ⬝ᵥ θ) := by simp [hx t ht]
    rw [apart (hy t ht), h2, ← max_add_add_left, h1]; exact max_closer _ _ _
  intro e
  by_contra g
  have g := not_le.1 g
  have lt : ∑ c, (p c)⁻¹ * ((w ⊔ θ) c - w0 c) ^ 2 < ∑ c, (p c)⁻¹ * (w c - w0 c) ^ 2 := by
    refine sum_lt_sum (fun c _ => mul_le_mul_of_nonneg_left ?_ (inv_nonneg.2 (hp c).le)) ⟨e, mem_univ e, mul_lt_mul_of_pos_left ?_ (inv_pos.2 (hp e))⟩
    · rw [Pi.sup_apply]; rcases le_total (θ c) (w c) with q | q
      · rw [sup_eq_left.2 q]
      · rw [sup_eq_right.2 q]; nlinarith [high c]
    · rw [Pi.sup_apply, sup_eq_right.2 g.le]; nlinarith [high e]
  have := least (w ⊔ θ)
  rw [left, left, en, en] at this
  have := mul_le_mul_of_nonneg_left links (inv_nonneg.2 hv.le)
  linarith

/-- **With shared keys they don't stay high**, though the keys can hold the truth and all first claims are high. Two acts with keys `(1, 0)` and `(1, 1)`; the first pays 0, the second would pay 1; both claim 1 at birth. One life of the first act, and the second claims `v / (1 + v)`. -/
theorem high_lost {v : ℝ} (hv : 0 < v) : let w := told v (1 : Matrix (Fin 2) (Fin 2) ℝ) ![1, 0] (fun _ => ![1, 0]) (fun _ => 0) 1
    ![1, 1] ⬝ᵥ ![1, 0] = (1:ℝ) ∧ ![1, 0] ⬝ᵥ ![0, 1] = (0:ℝ) ∧ ![1, 1] ⬝ᵥ ![0, 1] = (1:ℝ) ∧ ![1, 1] ⬝ᵥ w = v / (1 + v) := by
  have : v + 1 ≠ 0 := by positivity
  refine ⟨by simp, by simp, by simp, ?_⟩
  simp [told, cov, Belief.gain, Belief.spread]; field_simp; ring
end Again

/-! ### `stale` with noise -/

section Stale
open FarAct

/-- `FarAct.put` with noise `v`. -/
noncomputable def put (v : ℝ) (d : Key → ℝ) (p : ℝ) (m : (Key → ℝ) × Matrix Key Key ℝ) : (Key → ℝ) × Matrix Key Key ℝ := (m.1 + (p - d ⬝ᵥ m.1) • Belief.gain v m.2 d, Belief.stepP v d m.2)

/-- `FarAct.trip` with noise `v`. -/
noncomputable def trip (v : ℝ) (top : (Bool → ℝ) → Bool) (i j : Bool) (m : (Key → ℝ) × Matrix Key Key ℝ) : ((Key → ℝ) × Matrix Key Key ℝ) × ℝ :=
  let a := top fun c => m.1 (false, c)
  if a = i then
    let b := top fun c => m.1 (true, c)
    let p : ℝ := if b = j then 0 else 1
    (put v (Pi.single (true, b) 1) p (put v (Pi.single (false, a) 1 - Pi.single (true, b) 1) 0 m), p)
  else (put v (Pi.single (false, a) 1) (1 / 2) m, 1 / 2)

noncomputable def state (v : ℝ) (top : (Bool → ℝ) → Bool) (i j : Bool) (w : Key → ℝ) : ℕ → (Key → ℝ) × Matrix Key Key ℝ
  | 0 => (w, 1)
  | n + 1 => (trip v top i j (state v top i j w n)).1

/-- **`stale` holds with noise too, as long as the start isn't above about `1 / (6 v)`.** Any first claims in `(1/2, h]`, doubt 1 at birth, `(2 h - 1) (v² + 3 v) ≤ 1`: a first trip that pays 0, then 1/2 for ever. As `κ G / n` falls with the length of the life, a long enough life is caught from any start. -/
theorem stale_noise {v h : ℝ} (hv : 0 < v) (small : (2 * h - 1) * (v ^ 2 + 3 * v) ≤ 1) (top : (Bool → ℝ) → Bool) (ht : ∀ (W : Bool → ℝ) c, W c ≤ W (top W)) (w : Key → ℝ) (high : ∀ c, 1 / 2 < w c) (up : ∀ c, w c ≤ h) :
    ∃ i j, (trip v top i j (state v top i j w 0)).2 = 0 ∧ ∀ n, (trip v top i j (state v top i j w (n + 1))).2 = 1 / 2 := by
  set i := top fun c => w (false, c) with hi
  set j := top fun c => w (true, c) with hj
  refine ⟨i, j, by simp [trip, state, ← hi, ← hj], ?_⟩
  have other : ∀ m : (Key → ℝ) × Matrix Key Key ℝ, m.1 (false, i) < m.1 (false, !i) → top (fun c => m.1 (false, c)) = !i := fun m h => by
    have h1 := ht (fun c => m.1 (false, c)) (!i)
    by_contra g
    have : top (fun c => m.1 (false, c)) = i := by revert g; cases top (fun c => m.1 (false, c)) <;> cases i <;> simp
    simp only [this] at h1; exact absurd h (not_lt.2 h1)
  have go : ∀ m : (Key → ℝ) × Matrix Key Key ℝ, m.1 (false, i) < m.1 (false, !i) → trip v top i j m = (put v (Pi.single (false, !i) 1) (1 / 2) m, 1 / 2) := fun m h => by
    simp only [trip, other m h]; rw [ite_eq_right (by simp)]
  -- the first act claims at most 1/2, the other more; and the other's doubt is its own
  let Ok : (Key → ℝ) × Matrix Key Key ℝ → Prop := fun m => m.1 (false, i) ≤ 1 / 2 ∧ 1 / 2 < m.1 (false, !i) ∧ (∀ c, c ≠ (false, !i) → m.2 c (false, !i) = 0) ∧ 0 ≤ m.2 (false, !i) (false, !i) ∧ ∀ c e, m.2 c e = m.2 e c
  have one : Ok (state v top i j w 1) := by
    have e1 : state v top i j w 1 = put v (Pi.single (true, j) 1) 0 (put v (Pi.single (false, i) 1 - Pi.single (true, j) 1) 0 (w, 1)) := by simp [state, trip, ← hi, ← hj]
    set d : Key → ℝ := Pi.single (false, i) 1 - Pi.single (true, j) 1 with hd
    have da : d (false, i) = 1 := by simp [hd]
    have db : d (true, j) = -1 := by simp [hd]
    have dn : d (false, !i) = 0 := by simp [hd]
    have hS : Belief.spread v (1 : Matrix Key Key ℝ) d = v + 2 := by
      rw [Belief.spread, one_mulVec]; conv_lhs => rw [show d ⬝ᵥ d = d ⬝ᵥ (Pi.single (false, i) 1 - Pi.single (true, j) 1) from rfl]
      rw [dotProduct_sub, dotProduct_single, dotProduct_single, da, db]; norm_num
    have hg : Belief.gain v (1 : Matrix Key Key ℝ) d = (v + 2)⁻¹ • d := by rw [Belief.gain, hS, one_mulVec]
    set P := Belief.stepP v d (1 : Matrix Key Key ℝ) with hPd
    have hP : ∀ c e, P c e = (if c = e then 1 else 0) - (v + 2)⁻¹ * d c * d e := fun c e => by
      rw [hPd, stepP_apply (fun c e => by simp only [Matrix.one_apply, eq_comm]), hg, one_mulVec, Matrix.one_apply, Pi.smul_apply, smul_eq_mul]
    have sym : ∀ c e, P c e = P e c := fun c e => by rw [hP, hP]; simp only [eq_comm (a := c)]; ring
    have hPb : ∀ c, (P *ᵥ Pi.single (true, j) 1) c = P c (true, j) := fun c => by rw [mulVec_single, MulOpposite.op_one, one_smul, col_apply]
    have hv2 : v + 2 ≠ 0 := by positivity
    have hD : 0 < v ^ 2 + 3 * v + 1 := by positivity
    have hS2 : Belief.spread v P (Pi.single (true, j) 1) = (v ^ 2 + 3 * v + 1) / (v + 2) := by
      rw [Belief.spread, single_one_dotProduct, hPb, hP, db]; simp; field_simp; ring
    have hg2 : ∀ c, Belief.gain v P (Pi.single (true, j) 1) c = (v + 2) / (v ^ 2 + 3 * v + 1) * P c (true, j) := fun c => by
      rw [Belief.gain, hS2, Pi.smul_apply, hPb, smul_eq_mul, inv_div]
    have dw : d ⬝ᵥ w = w (false, i) - w (true, j) := by rw [hd, sub_dotProduct, single_one_dotProduct, single_one_dotProduct]
    have pn : ∀ c, P c (false, !i) = if c = (false, !i) then 1 else 0 := fun c => by rw [hP, dn]; ring
    have pnb : P (false, !i) (true, j) = 0 := by rw [hP, dn]; simp
    have pab : P (false, i) (true, j) = (v + 2)⁻¹ := by rw [hP, da, db]; simp
    have e2 : ∀ c, (state v top i j w 1).1 c = w c - (w (false, i) - w (true, j)) * ((v + 2)⁻¹ * d c) - (w (true, j) + (w (false, i) - w (true, j)) * (v + 2)⁻¹) * ((v + 2) / (v ^ 2 + 3 * v + 1) * P c (true, j)) := fun c => by
      rw [e1]; simp only [put, hg, single_one_dotProduct, Pi.add_apply, Pi.smul_apply, smul_eq_mul, dw]
      rw [← hPd, hg2, db]; ring
    have e3 : ∀ c e, (state v top i j w 1).2 c e = P c e - (v + 2) / (v ^ 2 + 3 * v + 1) * P c (true, j) * P e (true, j) := fun c e => by
      rw [e1]; simp only [put]; rw [← hPd, stepP_apply sym, hg2, hPb]
    refine ⟨?_, ?_, fun c hc => ?_, ?_, fun c e => ?_⟩
    · rw [e2, da, pab]
      have : w (false, i) - (w (false, i) - w (true, j)) * ((v + 2)⁻¹ * 1) - (w (true, j) + (w (false, i) - w (true, j)) * (v + 2)⁻¹) * ((v + 2) / (v ^ 2 + 3 * v + 1) * (v + 2)⁻¹) = (v * (v + 2) * w (false, i) + v * w (true, j)) / (v ^ 2 + 3 * v + 1) := by field_simp; ring
      rw [this, div_le_iff₀ hD]
      have u1 := mul_le_mul_of_nonneg_left (up (false, i)) (show 0 ≤ v * (v + 2) by positivity)
      have u2 := mul_le_mul_of_nonneg_left (up (true, j)) hv.le
      nlinarith
    · rw [e2, dn, pnb]; simpa using high (false, !i)
    · rw [e3, pn, pnb, ite_eq_right hc]; ring
    · rw [e3, pn, pnb]; simp
    · rw [e3, e3, sym c e]; ring
  have keep : ∀ m, Ok m → Ok (trip v top i j m).1 := fun m ⟨h1, h2, h3, h4, h5⟩ => by
    rw [go m (h1.trans_lt h2)]
    set q := m.2 (false, !i) (false, !i)
    have hq : 0 < v + q := by linarith
    have hQ : ∀ c, (m.2 *ᵥ Pi.single (false, !i) 1) c = m.2 c (false, !i) := fun c => by rw [mulVec_single, MulOpposite.op_one, one_smul, col_apply]
    have hg : ∀ c, Belief.gain v m.2 (Pi.single (false, !i) 1) c = (v + q)⁻¹ * m.2 c (false, !i) := fun c => by
      rw [Belief.gain, Belief.spread, single_one_dotProduct, hQ, Pi.smul_apply, hQ, smul_eq_mul]
    have w1 : ∀ c, (put v (Pi.single (false, !i) 1) (1 / 2) m).1 c = m.1 c + (1 / 2 - m.1 (false, !i)) * ((v + q)⁻¹ * m.2 c (false, !i)) := fun c => by
      simp only [put, single_one_dotProduct, Pi.add_apply, Pi.smul_apply, smul_eq_mul, hg]
    have p1 : ∀ c e, (put v (Pi.single (false, !i) 1) (1 / 2) m).2 c e = m.2 c e - (v + q)⁻¹ * m.2 c (false, !i) * m.2 e (false, !i) := fun c e => by
      simp only [put]; rw [stepP_apply h5, hg, hQ]
    refine ⟨?_, ?_, fun c hc => ?_, ?_, fun c e => ?_⟩
    · rw [w1, h3 (false, i) (by simp)]; simpa using h1
    · rw [w1]
      have : m.1 (false, !i) + (1 / 2 - m.1 (false, !i)) * ((v + q)⁻¹ * q) - 1 / 2 = (m.1 (false, !i) - 1 / 2) * (v / (v + q)) := by field_simp; ring
      have : 0 < (m.1 (false, !i) - 1 / 2) * (v / (v + q)) := mul_pos (by linarith) (div_pos hv hq)
      linarith
    · rw [p1, h3 c hc]; ring
    · rw [p1]
      have : q - (v + q)⁻¹ * q * q = q * v / (v + q) := by field_simp; ring
      change 0 ≤ q - (v + q)⁻¹ * q * q
      rw [this]; positivity
    · rw [p1, p1, h5 c e]; ring
  have all : ∀ n, Ok (state v top i j w (n + 1)) := fun n => by
    induction n with
    | zero => exact one
    | succ n ih => exact keep _ ih
  intro n
  obtain ⟨h1, h2, _⟩ := all n
  rw [go _ (h1.trans_lt h2)]
end Stale
end FarChecks
end Bamdp

#print axioms Bamdp.FarChecks.best_cancels
#print axioms Bamdp.FarChecks.second_term
#print axioms Bamdp.FarChecks.clock
#print axioms Bamdp.FarChecks.clear_needs
#print axioms Bamdp.FarChecks.same_facts
#print axioms Bamdp.FarChecks.mistakes_gone
#print axioms Bamdp.FarChecks.nothing_new
#print axioms Bamdp.FarChecks.high_stays
#print axioms Bamdp.FarChecks.high_lost
#print axioms Bamdp.FarChecks.stale_noise
