import BamdpNearBestMoves

/-!
# Reading `BamdpNearBestMoves`

* `act_floor`: what an act could show of a turn is what the kicks show (`δ²`) and what is paid for by being off (`strays`). So the floor needn't use the edge `L` of the box.
* `floor_long`: any agent owes `3 d Y² / (128 (1 + c) (1 + 2 c) δ²) · log (N / J)` for long lives. `ratio_long`, `ratio_late`: there `sure` is within `128 / 3 · (1 + c)² (1 + 2 c)` of any agent, and `3 (1 + c)`, however small the kicks. How long hangs on them.
* `floor_small`: while `δ² N` is small beside `Y √N` any agent owes `d Y √N / (20 (1 + c))`, kicked or not.
* `told_kicked`: who is told `v` earns at most `1 - d δ² / 2` an act in the kicked body; unkicked it is 1, and `1 / 2` for who never learns. With `δ = 1 / √m`, as in the table there, that is 0.
* `on_line`: unkicked, from ANY start, an agent that lives by a guess made of the places it saw (`ridge_span`: a ridge fit with one weight for all directions, to any numbers) never leaves the line through its start and the middle, and loses about `N / 4` in the mean. So `sure_stuck` isn't made by the write or by starting in the middle.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NearBestMoves
namespace Checks
open Ladder LossyMemory Account HeldPlan NearBest

/-! ### Two worlds, with what each act tells counted as it goes -/

section Two
variable {H A O : Type*} [Fintype O] {L : Life H A O} {σ : ℕ → H → A}

lemma mean_mono {e f : ℕ → H → ℝ} (h : ∀ n h, e n h ≤ f n h) : ∀ j n h', mean L σ e j n h' ≤ mean L σ f j n h'
  | _, 0, _ => by simp [mean]
  | 0, _ + 1, _ => h _ _
  | j + 1, n + 1, _ => sum_le_sum fun _ _ => mul_le_mul_of_nonneg_left (mean_mono h j n _) (L.nn _ _ _)

lemma mean_nn {e : ℕ → H → ℝ} (h : ∀ n h, 0 ≤ e n h) : ∀ j n h', 0 ≤ mean L σ e j n h'
  | _, 0, _ => by simp [mean]
  | 0, _ + 1, _ => h _ _
  | j + 1, n + 1, _ => sum_nonneg fun _ _ => mul_nonneg (L.nn _ _ _) (mean_nn h j n _)

lemma mean_lin (a b : ℝ) (e : ℕ → H → ℝ) : ∀ j n h, j < n → mean L σ (fun n h => a * e n h + b) j n h = a * mean L σ e j n h + b
  | _, 0, _, hj => by omega
  | 0, _ + 1, _, _ => rfl
  | j + 1, n + 1, h, hj => by
    simp only [mean]
    rw [sum_congr rfl fun o _ => by rw [mean_lin a b e j n _ (by omega)]]
    simp only [mul_add, sum_add_distrib, ← sum_mul, L.one, one_mul, mul_sum]
    congr 1; exact sum_congr rfl fun _ _ => by ring

/-- `still_two`, with a toll `τ` for what each act tells in place of one bound for all. -/
lemma still_sum {L' : Life H A O} (hn : L'.next = L.next) {e e' τ τ' : ℕ → H → ℝ} {D : ℕ → ℝ} (hD : ∀ n, 0 ≤ D n)
    (far : ∀ n h p q, 0 ≤ p → 0 ≤ q → har p q * D n ≤ p * e n h + q * e' n h)
    (tells : ∀ n h p q, 0 ≤ p → 0 ≤ q → har p q - (p * τ n h + q * τ' n h) ≤ ∑ o, har (p * L.p h (σ n h) o) (q * L'.p h (σ n h) o)) :
    ∀ j n h p q, 0 ≤ p → 0 ≤ q → j < n → D (n - 1 - j) * (har p q - p * ∑ k ∈ range j, mean L σ τ k n h - q * ∑ k ∈ range j, mean L' σ τ' k n h) ≤ p * mean L σ e j n h + q * mean L' σ e' j n h
  | _, 0, _, _, _, _, _, hj => by omega
  | 0, n + 1, h, p, q, hp, hq, _ => by simpa [mean, mul_comm] using far n h p q hp hq
  | j + 1, n + 1, h, p, q, hp, hq, hj => by
    have h1 := sum_le_sum fun o (_ : o ∈ univ) => still_sum hn hD far tells j n (L.next h (σ n h) o) (p * L.p h (σ n h) o) (q * L'.p h (σ n h) o) (mul_nonneg hp (L.nn _ _ _)) (mul_nonneg hq (L'.nn _ _ _)) (by omega)
    have h2 := mul_le_mul_of_nonneg_left (tells n h p q hp hq) (hD (n - 1 - j))
    have e1 : ∑ o, D (n - 1 - j) * (har (p * L.p h (σ n h) o) (q * L'.p h (σ n h) o) - p * L.p h (σ n h) o * ∑ k ∈ range j, mean L σ τ k n (L.next h (σ n h) o) - q * L'.p h (σ n h) o * ∑ k ∈ range j, mean L' σ τ' k n (L.next h (σ n h) o)) =
        D (n - 1 - j) * (∑ o, har (p * L.p h (σ n h) o) (q * L'.p h (σ n h) o) - p * ∑ k ∈ range j, ∑ o, L.p h (σ n h) o * mean L σ τ k n (L.next h (σ n h) o) - q * ∑ k ∈ range j, ∑ o, L'.p h (σ n h) o * mean L' σ τ' k n (L.next h (σ n h) o)) := by
      rw [← mul_sum, sum_sub_distrib, sum_sub_distrib]
      congr 2
      · congr 1; rw [sum_comm, mul_sum]; exact sum_congr rfl fun o _ => by rw [← mul_sum]; ring
      · rw [sum_comm, mul_sum]; exact sum_congr rfl fun o _ => by rw [← mul_sum]; ring
    rw [e1] at h1
    rw [sum_range_succ', sum_range_succ', show n + 1 - 1 - (j + 1) = n - 1 - j by omega]
    simp only [mean, hn]
    rw [sum_add_distrib] at h1
    have e2 : p * ∑ o, L.p h (σ n h) o * mean L σ e j n (L.next h (σ n h) o) = ∑ o, p * L.p h (σ n h) o * mean L σ e j n (L.next h (σ n h) o) := by rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
    have e3 : q * ∑ o, L'.p h (σ n h) o * mean L' σ e' j n (L.next h (σ n h) o) = ∑ o, q * L'.p h (σ n h) o * mean L' σ e' j n (L.next h (σ n h) o) := by rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
    rw [e2, e3]; linarith
end Two

/-! ### How far from the target a body strays -/

section Stray
variable {H : Type*} {m : ℕ} {C c δ L Y : ℝ}

/-- How far a place is from the target on circle `i`, squared. -/
def stray (v : Fin m × Bool → ℝ) (i : Fin m) (y : Fin m × Bool → ℝ) : ℝ := ∑ s, (y (i, s) - v (i, s)) ^ 2

lemma stray_nn (v) (i : Fin m) (y) : 0 ≤ stray v i y := sum_nonneg fun _ _ => sq_nonneg _

lemma one_stray (hc : 0 ≤ c) (n) (v x y : Fin m × Bool → ℝ) (i) :
    (1 + c) * stray v i y ≤ c * stray v i x + 2 * (1 + c) * ((1 + pull c n + c) / 2 * ∑ s, (y (i, s) - best c n x v (i, s)) ^ 2) := by
  have hp := (pull_ok hc n).1
  set a := 1 + pull c n with ha
  have a1 : 1 ≤ a := by linarith
  have hb : 0 < a + c := by linarith
  simp only [stray, mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun s _ => ?_
  set X := x (i, s) - v (i, s) with hX
  set e := y (i, s) - best c n x v (i, s) with he
  have e1 : y (i, s) - v (i, s) = e + c / (a + c) * X := by rw [he, hX]; unfold best; rw [← ha]; field_simp; ring
  have h1 : (e + c / (a + c) * X) ^ 2 ≤ (a + c) / a * e ^ 2 + c / (a + c) * X ^ 2 := by
    have : (a + c) / a * e ^ 2 + c / (a + c) * X ^ 2 - (e + c / (a + c) * X) ^ 2 = a * c / (a + c) ^ 2 * (X - (a + c) / a * e) ^ 2 := by field_simp; ring
    have h2 : 0 ≤ a * c / (a + c) ^ 2 * (X - (a + c) / a * e) ^ 2 := by positivity
    linarith
  have h2 : (a + c) / a * e ^ 2 ≤ (a + c) * e ^ 2 := mul_le_mul_of_nonneg_right (div_le_self hb.le a1) (sq_nonneg _)
  have h3 : (1 + c) * (c / (a + c)) ≤ c := by rw [← mul_div_assoc, div_le_iff₀ hb]; nlinarith
  have h4 := mul_le_mul_of_nonneg_right h3 (sq_nonneg X)
  have h5 := mul_le_mul_of_nonneg_left (h1.trans (add_le_add h2 le_rfl)) (by linarith : 0 ≤ 1 + c)
  rw [e1]; linarith

lemma stray_land (v y : Fin m × Bool → ℝ) (i) : toss (fun ε => stray v i (land δ y ε)) = stray v i y + 2 * δ ^ 2 := by
  have h1 : ∀ ε, stray v i (land δ y ε) = (stray v i y + 2 * δ ^ 2) + ∑ s, 2 * δ * (y (i, s) - v (i, s)) * sgn (ε (i, s)) := fun ε => by
    have h2 := sgn_sq (ε (i, true)); have h3 := sgn_sq (ε (i, false))
    simp only [stray, land, Fintype.sum_bool]; linear_combination δ ^ 2 * h2 + δ ^ 2 * h3
  simp only [h1, toss_add, toss_const, toss_sum, toss_mul, toss_sgn, mul_zero, sum_const_zero, add_zero]

variable {v : Fin m × Bool → ℝ} (hY : 0 < Y) (hr : ∀ (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - δ)) ε, |pays C c v x.1 y.1 (land δ y.1 ε)| ≤ Y / 2) {b : H → Box (Fin m × Bool) L} {nx : H → Box (Fin m × Bool) (L - δ) → (Fin m × Bool → Bool) × Bool → H}

/-- What an act lacks on circle `i` (`lackOn`, for any `v`). -/
noncomputable def lackAt (c : ℝ) (v : Fin m × Bool → ℝ) (b : H → Box (Fin m × Bool) L) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i : Fin m) (n : ℕ) (h : H) : ℝ := (1 + pull c n + c) / 2 * ∑ s, ((σ n h).1 (i, s) - best c n (b h).1 v (i, s)) ^ 2

/-- How far the act is from the target there. -/
def strayAt (v : Fin m × Bool → ℝ) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i : Fin m) (n : ℕ) (h : H) : ℝ := stray v i (σ n h).1

/-- **An agent strays from the target only by what it loses and by the kicks.** -/
lemma strays (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i : Fin m) : ∀ j n h, j ≤ n →
    ∑ k ∈ range j, mean (kicked hY hr b nx) σ (strayAt v σ i) k n h ≤ c * stray v i (b h).1 + 2 * (1 + c) * ∑ k ∈ range j, mean (kicked hY hr b nx) σ (lackAt c v b σ i) k n h + 2 * c * δ ^ 2 * j
  | 0, n, h, _ => by simpa using mul_nonneg hc (stray_nn _ _ _)
  | j + 1, 0, _, hj => by omega
  | j + 1, n + 1, h, hj => by
    set W := kicked hY hr b nx with hW
    obtain ⟨K, hK⟩ : ∃ K, K = 2 * (1 + c) := ⟨_, rfl⟩
    have ih : ∀ o, ∑ k ∈ range j, mean W σ (strayAt v σ i) k n (W.next h (σ n h) o) ≤ c * stray v i (b (W.next h (σ n h) o)).1 + K * ∑ k ∈ range j, mean W σ (lackAt c v b σ i) k n (W.next h (σ n h) o) + 2 * c * δ ^ 2 * j := fun o => by
      rw [hK]; exact strays hb hc σ i j n _ (by omega)
    have h1 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (ih o) (W.nn h (σ n h) o)
    have h2 : ∑ o, W.p h (σ n h) o * stray v i (b (W.next h (σ n h) o)).1 = stray v i (σ n h).1 + 2 * δ ^ 2 := by
      rw [← stray_land]
      refine Eq.trans (sum_congr rfl fun o _ => by change _ * stray v i (b (nx h (σ n h) o)).1 = W.p h (σ n h) o * stray v i (land δ (σ n h).1 o.1); rw [hb]) ?_
      rw [hW, kicked_mean]; congr 1; funext ε; ring_nf
    have h3 : (1 + c) * strayAt v σ i n h ≤ c * stray v i (b h).1 + K * lackAt c v b σ i n h := by rw [hK]; exact one_stray hc n v (b h).1 (σ n h).1 i
    change _ = strayAt v σ i n h + _ at h2
    rw [← hK]
    rw [sum_range_succ', sum_range_succ']
    simp only [mean]
    rw [sum_comm (s := range j), sum_comm (s := range j)]
    simp only [← mul_sum]
    simp only [mul_add, sum_add_distrib] at h1
    have e1 : ∑ o, W.p h (σ n h) o * (c * stray v i (b (W.next h (σ n h) o)).1) = c * (strayAt v σ i n h + 2 * δ ^ 2) := by rw [← h2, mul_sum]; exact sum_congr rfl fun _ _ => by ring
    have e2 : ∑ o, W.p h (σ n h) o * (K * ∑ k ∈ range j, mean W σ (lackAt c v b σ i) k n (W.next h (σ n h) o)) = K * ∑ o, W.p h (σ n h) o * ∑ k ∈ range j, mean W σ (lackAt c v b σ i) k n (W.next h (σ n h) o) := by rw [mul_sum]; exact sum_congr rfl fun _ _ => by ring
    rw [e1, e2, ← sum_mul, W.one, one_mul] at h1
    push_cast; linarith
end Stray

/-! ### A floor that counts what the act itself could show -/

section Prior
open MeasureTheory
variable {H : Type*} {m : ℕ} {C c δ L Y : ℝ}

lemma stray_start (hm : 0 < m) (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (i) : stray (dir t) i x.1 ≤ 4 * L ^ 2 + 2 / m := by
  have h1 := dir_on hm t i
  have h2 := fun s => sq_le_sq' (abs_le.1 (x.2 (i, s))).1 (abs_le.1 (x.2 (i, s))).2
  have h3 := h2 true; have h4 := h2 false
  simp only [stray, Fintype.sum_bool]
  rw [show (2 : ℝ) / m = 2 * (1 / m) by ring, ← h1]
  nlinarith [sq_nonneg (x.1 (i, true) + dir t (i, true)), sq_nonneg (x.1 (i, false) + dir t (i, false))]

/-- What an act shows of a turn: by how far it is from the target, and by the kick. -/
lemma shows (hm : 0 < m) (t : Fin m → Circle) (i) (u : Circle) (y : Fin m × Bool → ℝ) :
    toss (fun ε => (∑ s, land δ y ε (i, s) * (dir t (i, s) - dir (turnBy i u * t) (i, s))) ^ 2) ≤ ‖(u : ℂ) - 1‖ ^ 2 / m * ((stray (dir t) i y + stray (dir (turnBy i u * t)) i y) / 2 + δ ^ 2) := by
  have len := turn_len hm t i u
  have r1 := dir_on hm t i
  have r2 := dir_on hm (turnBy i u * t) i
  set v := dir t; set v' := dir (turnBy i u * t)
  set D := ‖(u : ℂ) - 1‖ ^ 2 / m
  rw [Fintype.sum_bool] at len
  have h1 : ∀ ε, (∑ s, land δ y ε (i, s) * (v (i, s) - v' (i, s))) ^ 2 = ((∑ s, y (i, s) * (v (i, s) - v' (i, s))) ^ 2 + δ ^ 2 * D) + (∑ s, 2 * (∑ s, y (i, s) * (v (i, s) - v' (i, s))) * δ * (v (i, s) - v' (i, s)) * sgn (ε (i, s)) + 2 * δ ^ 2 * (v (i, true) - v' (i, true)) * (v (i, false) - v' (i, false)) * (sgn (ε (i, true)) * sgn (ε (i, false)))) := fun ε => by
    have h2 := sgn_sq (ε (i, true)); have h3 := sgn_sq (ε (i, false))
    rw [← len]
    simp only [land, Fintype.sum_bool]; linear_combination δ ^ 2 * (v (i, true) - v' (i, true)) ^ 2 * h2 + δ ^ 2 * (v (i, false) - v' (i, false)) ^ 2 * h3
  simp only [h1]
  rw [toss_add, toss_const, toss_add, toss_sum, toss_mul, toss_two]
  simp only [toss_mul, toss_sgn, Prod.mk.injEq, true_and, Bool.true_eq_false, ite_false, mul_zero, sum_const_zero, add_zero]
  have h4 : ∑ s, y (i, s) * (v (i, s) - v' (i, s)) = ∑ s, (y (i, s) - (v (i, s) + v' (i, s)) / 2) * (v (i, s) - v' (i, s)) := by
    simp only [Fintype.sum_bool]; linear_combination (r1 - r2) / 2
  have h5 := sum_mul_sq_le_sq_mul_sq univ (fun s => y (i, s) - (v (i, s) + v' (i, s)) / 2) (fun s => v (i, s) - v' (i, s))
  rw [← h4] at h5
  have h6 : ∑ s, (y (i, s) - (v (i, s) + v' (i, s)) / 2) ^ 2 ≤ (stray v i y + stray v' i y) / 2 := by
    simp only [stray, ← sum_add_distrib, sum_div]
    exact sum_le_sum fun s _ => by nlinarith [sq_nonneg (v (i, s) - v' (i, s))]
  have h7 : ∑ s, (v (i, s) - v' (i, s)) ^ 2 = D := by rw [Fintype.sum_bool]; exact len
  rw [h7] at h5
  have := mul_le_mul_of_nonneg_right h6 (by positivity : 0 ≤ D)
  linarith

variable (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - δ)) ε, |pays C c (dir t) x.1 y.1 (land δ y.1 ε)| ≤ Y / 2) {b : H → Box (Fin m × Bool) L} {nx : H → Box (Fin m × Bool) (L - δ) → (Fin m × Bool → Bool) × Bool → H}

/-- What an agent loses on circle `i` in `N` acts, in the mean over the prior. -/
noncomputable def lost (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - δ)) ε, |pays C c (dir t) x.1 y.1 (land δ y.1 ε)| ≤ Y / 2) (b : H → Box (Fin m × Bool) L) (nx : H → Box (Fin m × Bool) (L - δ) → (Fin m × Bool → Bool) × Bool → H) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (N : ℕ) (h : H) (i : Fin m) : ℝ :=
  ∑ k ∈ range N, ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) k N h ∂even m

lemma lackOn_nn (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i : Fin m) (t n) (h : H) : 0 ≤ lackOn c b σ i t n h :=
  mul_nonneg (by linarith [(pull_ok hc n).1]) (sum_nonneg fun _ _ => sq_nonneg _)

lemma act_nn (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (i : Fin m) (k N) (h : H) : 0 ≤ ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) k N h ∂even m :=
  integral_nonneg fun t => mean_nn (fun n h => lackOn_nn hc σ i t n h) k N h

lemma all_lost (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (N h) :
    ∑ i, lost hY hr b nx σ N h i = ∫ t, (said C c δ (dir t) N (b h).1 - earn (kicked hY (hr t) b nx) σ N h) ∂even m := by
  rw [loses hY hr hb hc]; unfold lost; rw [sum_comm]
  refine sum_congr rfl fun k _ => ?_
  rw [← integral_finsetSum (f := fun i t => mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) k N h) _ fun i _ => fine (mean_cont hY hr σ (lackOn_cont σ i) k N h)]
  simp only [mean_sum]

/-- **What the `j`-th act lacks on a circle**, by what the acts before could have shown: no more than what was lost by then and what the kicks did. -/
theorem act_floor (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hm : 0 < m) (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {j N : ℕ} (hj : j < N) {s : ℝ} (hs : 0 ≤ s) (hs4 : s ≤ 4) (h i) :
    cares c (N - 1 - j) * (s / m) * (1 / 2 - s / m / (3 * Y ^ 2) * (c * (4 * L ^ 2 + 2 / m) + 2 * (1 + c) * lost hY hr b nx σ N h i + (2 * c + 1 / 2) * δ ^ 2 * j)) ≤ 2 * ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) j N h ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  obtain ⟨u, hu⟩ := point hs hs4
  set M := fun t => mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) j N h with hM
  set T := fun t => ∑ k ∈ range N, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) k N h with hT
  have cM : Continuous M := mean_cont hY hr σ (lackOn_cont σ i) j N h
  have cT : Continuous T := continuous_finsetSum _ fun k _ => mean_cont hY hr σ (lackOn_cont σ i) k N h
  have eT : ∫ t, T t ∂even m = lost hY hr b nx σ N h i := integral_finsetSum (f := fun k t => mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) k N h) _ fun k _ => fine (mean_cont hY hr σ (lackOn_cont σ i) k N h)
  set κ := s / m / (3 * Y ^ 2) with hκ
  have hκ0 : 0 ≤ κ := by positivity
  have hD0 : 0 ≤ cares c (N - 1 - j) * (s / m) := mul_nonneg (cares_nonneg hc _) (by positivity)
  set a0 := c * (4 * L ^ 2 + 2 / m) + 2 * c * δ ^ 2 * j with ha0
  have stays : ∀ t, ∑ k ∈ range j, mean (kicked hY (hr t) b nx) σ (strayAt (dir t) σ i) k N h ≤ a0 + 2 * (1 + c) * T t := fun t => by
    have h1 := strays hY (hr t) hb hc σ i j N h hj.le
    have h2 := mul_le_mul_of_nonneg_left (stray_start hm t (b h) i) hc
    have h3 : ∑ k ∈ range j, mean (kicked hY (hr t) b nx) σ (lackAt c (dir t) b σ i) k N h ≤ T t := sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hj.le) fun k _ _ => mean_nn (fun n h => lackOn_nn hc σ i t n h) k N h
    have h4 := mul_le_mul_of_nonneg_left h3 (by linarith : 0 ≤ 2 * (1 + c))
    linarith
  have key : ∀ t, cares c (N - 1 - j) * (s / m) * (1 / 2 - κ * (a0 + (1 + c) * (T t + T (turnBy i u * t)) + δ ^ 2 * j / 2)) ≤ M t + M (turnBy i u * t) := fun t => by
    set t' := turnBy i u * t with ht'
    have len := turn_len hm t i u
    rw [← ht', hu] at len
    have tells : ∀ n h p q, 0 ≤ p → 0 ≤ q → har p q - (p * (κ / 2 * strayAt (dir t) σ i n h + κ * δ ^ 2 / 4) + q * (κ / 2 * strayAt (dir t') σ i n h + κ * δ ^ 2 / 4)) ≤ ∑ o, har (p * (kicked hY (hr t) b nx).p h (σ n h) o) (q * (kicked hY (hr t') b nx).p h (σ n h) o) := fun n h p q hp hq => by
      set a := σ n h with ha
      set R := fun ε => pays C c (dir t) (b h).1 a.1 (land δ a.1 ε) / Y with hR
      set R' := fun ε => pays C c (dir t') (b h).1 a.1 (land δ a.1 ε) / Y with hR'
      have small : ∀ t ε, |pays C c (dir t) (b h).1 a.1 (land δ a.1 ε) / Y| ≤ 1 / 2 := fun t ε => by rw [abs_div, abs_of_pos hY, div_le_iff₀ hY]; linarith [hr t (b h) a ε]
      have e1 : ∑ o, har (p * (kicked hY (hr t) b nx).p h a o) (q * (kicked hY (hr t') b nx).p h a o) = toss fun ε => har (p * ((1 + R ε) / 2)) (q * ((1 + R' ε) / 2)) + har (p * ((1 - R ε) / 2)) (q * ((1 - R' ε) / 2)) := by
        rw [Fintype.sum_prod_type]
        refine sum_congr rfl fun ε _ => ?_
        rw [Fintype.sum_bool, mul_add, ← har_mul, ← har_mul]
        simp only [kicked, sgn, ite_true, Bool.false_eq_true, ite_false, hR, hR']
        congr 2 <;> ring
      rw [e1]
      refine le_trans ?_ (toss_le fun ε => har_step hp hq (small t ε) (small t' ε))
      have h3 : ∀ ε, R ε - R' ε = (∑ s, land δ a.1 ε (i, s) * (dir t (i, s) - dir t' (i, s))) / Y := fun ε => by
        rw [hR, hR', ← sub_div]; congr 1
        simp only [pays, add_sub_add_left_eq_sub, ← sum_sub_distrib]
        rw [Fintype.sum_prod_type, sum_eq_single i (fun i' _ hi => sum_eq_zero fun s _ => by rw [turn_off t i u (j := (i', s)) hi]; ring) (by simp)]
        exact sum_congr rfl fun s _ => by ring
      have h4 := shows (δ := δ) hm t i u a.1
      rw [← ht', hu] at h4
      have h5 : toss (fun ε => har p q - har p q * (R ε - R' ε) ^ 2 / 3) = har p q - har p q / (3 * Y ^ 2) * toss (fun ε => (∑ s, land δ a.1 ε (i, s) * (dir t (i, s) - dir t' (i, s))) ^ 2) := by
        have : ∀ ε, har p q - har p q * (R ε - R' ε) ^ 2 / 3 = har p q + -(har p q / (3 * Y ^ 2)) * (∑ s, land δ a.1 ε (i, s) * (dir t (i, s) - dir t' (i, s))) ^ 2 := fun ε => by rw [h3]; field_simp; ring
        simp only [this, toss_add, toss_const, toss_mul]; ring
      change _ ≤ toss (fun ε => har p q - har p q * (R ε - R' ε) ^ 2 / 3)
      rw [h5]
      have hh := har_nonneg hp hq
      have h6 := mul_le_mul_of_nonneg_left h4 (by positivity : 0 ≤ har p q / (3 * Y ^ 2))
      have e2 : har p q / (3 * Y ^ 2) * (s / m * ((stray (dir t) i a.1 + stray (dir t') i a.1) / 2 + δ ^ 2)) = κ * (har p q * (stray (dir t) i a.1 / 2) + har p q * (stray (dir t') i a.1 / 2) + har p q * δ ^ 2) := by rw [hκ]; field_simp
      rw [e2] at h6
      have hp1 : har p q ≤ p := by
        rcases (add_nonneg hp hq).eq_or_lt with h | h
        · rw [har, ← h]; simpa using hp
        · rw [har, div_le_iff₀ h]; nlinarith [mul_nonneg hp hp]
      have hq1 : har p q ≤ q := by
        rcases (add_nonneg hp hq).eq_or_lt with h | h
        · rw [har, ← h]; simpa using hq
        · rw [har, div_le_iff₀ h]; nlinarith [mul_nonneg hq hq]
      have h4q : har p q ≤ (p + q) / 4 := by
        rcases (add_nonneg hp hq).eq_or_lt with h | h
        · rw [har, ← h]; simp
        · rw [har, div_le_iff₀ h]; nlinarith [sq_nonneg (p - q)]
      have h7 := add_le_add (add_le_add (mul_le_mul_of_nonneg_right hp1 (by linarith [stray_nn (dir t) i a.1] : 0 ≤ stray (dir t) i a.1 / 2)) (mul_le_mul_of_nonneg_right hq1 (by linarith [stray_nn (dir t') i a.1] : 0 ≤ stray (dir t') i a.1 / 2))) (mul_le_mul_of_nonneg_right h4q (sq_nonneg δ))
      have h8 := mul_le_mul_of_nonneg_left h7 hκ0
      simp only [strayAt, ← ha]; linarith
    have h1 := still_sum (L := kicked hY (hr t) b nx) (L' := kicked hY (hr t') b nx) (σ := σ) rfl (e := lackOn c b σ i t) (e' := lackOn c b σ i t') (D := fun n => cares c n * (s / m)) (fun n => mul_nonneg (cares_nonneg hc n) (by positivity)) (fun n h p q hp hq => by
        have h2 : 1 + pull c n + c ≠ 0 := by linarith [(pull_ok hc n).1]
        have h0 : 0 ≤ (1 + pull c n + c) / 2 := by linarith [(pull_ok hc n).1]
        have h3 : cares c n * (s / m) = (1 + pull c n + c) / 2 * ∑ x, (best c n (b h).1 (dir t') (i, x) - best c n (b h).1 (dir t) (i, x)) ^ 2 := by
          rw [← len, mul_sum, mul_sum]; refine sum_congr rfl fun x _ => ?_
          unfold cares best; field_simp; ring
        rw [h3, lackOn, lackOn, mul_left_comm (har p q), mul_left_comm p, mul_left_comm q, ← mul_add]
        refine mul_le_mul_of_nonneg_left ?_ h0
        simp only [mul_sum, ← sum_add_distrib]
        refine sum_le_sum fun x _ => ?_
        have h4 := har_sq hp hq (x := (σ n h).1 (i, x) - best c n (b h).1 (dir t) (i, x)) (y := -((σ n h).1 (i, x) - best c n (b h).1 (dir t') (i, x)))
        rw [neg_sq] at h4; refine le_trans (le_of_eq ?_) h4; ring) tells j N h 1 1 zero_le_one zero_le_one hj
    have e3 : ∀ t, ∑ k ∈ range j, mean (kicked hY (hr t) b nx) σ (fun n h => κ / 2 * strayAt (dir t) σ i n h + κ * δ ^ 2 / 4) k N h = κ / 2 * ∑ k ∈ range j, mean (kicked hY (hr t) b nx) σ (strayAt (dir t) σ i) k N h + j * (κ * δ ^ 2 / 4) := fun t => by
      rw [sum_congr rfl fun k hk => mean_lin _ _ _ k N h ((mem_range.1 hk).trans hj), sum_add_distrib, ← mul_sum]; simp
    have e4 : har 1 1 = 1 / 2 := by norm_num [har]
    rw [e3, e3, e4, one_mul, one_mul, one_mul, one_mul] at h1
    refine le_trans (mul_le_mul_of_nonneg_left ?_ hD0) h1
    have h5 := mul_le_mul_of_nonneg_left (add_le_add (stays t) (stays t')) (by positivity : 0 ≤ κ / 2)
    linarith
  have c1 : Continuous fun t => T (turnBy i u * t) := cT.comp (continuous_const.mul continuous_id)
  have c2 : Continuous fun t => M (turnBy i u * t) := cM.comp (continuous_const.mul continuous_id)
  have h1 := integral_mono (μ := even m) (fine (by fun_prop)) ((fine cM).add (fine c2)) key
  simp only [Pi.add_apply] at h1
  rw [integral_add (fine cM) (fine c2), integral_mul_left_eq_self M (turnBy i u), integral_const_mul] at h1
  have h2 : ∫ t, (1 / 2 - κ * (a0 + (1 + c) * (T t + T (turnBy i u * t)) + δ ^ 2 * j / 2)) ∂even m = 1 / 2 - κ * (a0 + 2 * (1 + c) * lost hY hr b nx σ N h i + δ ^ 2 * j / 2) := by
    have : ∀ t, 1 / 2 - κ * (a0 + (1 + c) * (T t + T (turnBy i u * t)) + δ ^ 2 * j / 2) = (1 / 2 - κ * (a0 + δ ^ 2 * j / 2)) + -(κ * (1 + c)) * (T t + T (turnBy i u * t)) := fun t => by ring
    simp only [this]
    rw [integral_add (f := fun _ => 1 / 2 - κ * (a0 + δ ^ 2 * j / 2)) (g := fun t => -(κ * (1 + c)) * (T t + T (turnBy i u * t))) (integrable_const _) (fine (continuous_const.mul (cT.add c1))), integral_const_mul, integral_add (fine cT) (fine c1), integral_mul_left_eq_self T (turnBy i u), eT]
    simp only [integral_const, probReal_univ, one_smul]; ring
  rw [h2] at h1
  refine le_trans (le_of_eq ?_) (h1.trans (le_of_eq (by ring)))
  rw [ha0]; ring

/-- With the turn picked for it: `B` is at least what could have been learned. -/
theorem act_pick (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hm : 0 < m) (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {j N : ℕ} (hj : j < N) (h i) {B : ℝ} (hB : 0 < B)
    (le : c * (4 * L ^ 2 + 2 / m) + 2 * (1 + c) * lost hY hr b nx σ N h i + (2 * c + 1 / 2) * δ ^ 2 * j ≤ B) :
    min (4 / (m : ℝ)) (3 * Y ^ 2 / (4 * B)) / (16 * (1 + c)) ≤ ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) j N h ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  set D := min (4 / (m : ℝ)) (3 * Y ^ 2 / (4 * B)) with hD
  have D0 : 0 ≤ D := by positivity
  have h1 := act_floor hY hr hb hm hc σ hj (s := D * m) (by positivity) ((mul_le_mul_of_nonneg_right (min_le_left _ _) hm'.le).trans (le_of_eq (by field_simp))) h i
  rw [mul_div_cancel_right₀ _ hm'.ne'] at h1
  have h2 : D / (3 * Y ^ 2) * B ≤ 1 / 4 := by
    calc _ ≤ 3 * Y ^ 2 / (4 * B) / (3 * Y ^ 2) * B := by gcongr; exact min_le_right _ _
      _ = 1 / 4 := by field_simp
  have h3 := mul_le_mul_of_nonneg_left le (by positivity : 0 ≤ D / (3 * Y ^ 2))
  have h4 := mul_le_mul (cares_ge hc (N - 1 - j)) (le_refl D) D0 (cares_nonneg hc _)
  have h5 := mul_le_mul_of_nonneg_left (by linarith : (1 : ℝ) / 4 ≤ 1 / 2 - D / (3 * Y ^ 2) * (c * (4 * L ^ 2 + 2 / m) + 2 * (1 + c) * lost hY hr b nx σ N h i + (2 * c + 1 / 2) * δ ^ 2 * j)) (mul_nonneg (cares_nonneg hc (N - 1 - j)) D0)
  have e1 : D / (16 * (1 + c)) = 1 / (2 * (1 + c)) * D * (1 / 4) / 2 := by field_simp; ring
  rw [e1]; linarith

lemma log_sum {J : ℕ} (hJ : 0 < J) : ∀ n : ℕ, Real.log ((J + n : ℕ) / J) ≤ ∑ k ∈ range n, 1 / ((J : ℝ) + k)
  | 0 => by simp [hJ.ne']
  | n + 1 => by
    have hJ' : (0 : ℝ) < J := Nat.cast_pos.2 hJ
    have h0 : (0 : ℝ) < J + n := by positivity
    have h1 := Real.log_le_sub_one_of_pos (show (0 : ℝ) < (J + n + 1) / (J + n) by positivity)
    have h2 := log_sum hJ n
    rw [Real.log_div (by positivity) h0.ne', show ((J : ℝ) + n + 1) / (J + n) - 1 = 1 / (J + n) by field_simp; ring] at h1
    rw [Real.log_div (by positivity) hJ'.ne'] at h2 ⊢
    rw [sum_range_succ]; push_cast at h2 ⊢; rw [← add_assoc]; linarith

/-- **A floor that hangs on the kick and not on the box**: `~ d Y² / δ² · log N`, for any agent, once `N` is beyond some `J` that hangs on `m, Y, L, c, δ`. -/
theorem floor_long (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 < δ) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {J N : ℕ} (hJ : 0 < J) (hJN : J ≤ N)
    (far : 3 * Y ^ 2 * m ≤ 16 * (1 + 2 * c) * δ ^ 2 * J)
    (long : c * (4 * L ^ 2 + 2 / m) + 2 * (1 + c) * (3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2) * Real.log (N / J)) ≤ δ ^ 2 * J / 2) (h) :
    m * (3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2) * Real.log (N / J)) ≤ ∫ t, (said C c δ (dir t) N (b h).1 - earn (kicked hY (hr t) b nx) σ N h) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hJ' : (0 : ℝ) < J := Nat.cast_pos.2 hJ
  set G := 3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2) with hG
  have G0 : 0 ≤ G := by positivity
  rw [← all_lost hY hr hb hc]
  have one : ∀ i, G * Real.log (N / J) ≤ lost hY hr b nx σ N h i := fun i => by
    by_contra hlt
    push Not at hlt
    refine absurd hlt (not_lt.2 ?_)
    obtain ⟨n, rfl⟩ := Nat.exists_eq_add_of_le hJN
    have h1 := mul_le_mul_of_nonneg_left hlt.le (by linarith : 0 ≤ 2 * (1 + c))
    have each : ∀ k ∈ range n, G * (1 / ((J : ℝ) + k)) ≤ ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) (J + k) (J + n) h ∂even m := fun k hk => by
      have hk' := mem_range.1 hk
      have k0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      refine le_trans (le_of_eq ?_) (act_pick hY hr hb hm hc σ (j := J + k) (N := J + n) (by omega) h i (B := (1 + 2 * c) * δ ^ 2 * (J + k)) (by positivity) ?_)
      · rw [min_eq_right]
        · rw [hG]; field_simp; norm_num
        · rw [div_le_div_iff₀ (by positivity) hm']
          have : 0 ≤ 16 * (1 + 2 * c) * δ ^ 2 * k := by positivity
          linarith
      · have : 0 ≤ δ ^ 2 * k := by positivity
        push_cast; linarith
    calc _ ≤ G * ∑ k ∈ range n, 1 / ((J : ℝ) + k) := mul_le_mul_of_nonneg_left (log_sum hJ n) G0
      _ ≤ ∑ k ∈ range n, ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) (J + k) (J + n) h ∂even m := by rw [mul_sum]; exact sum_le_sum each
      _ ≤ _ := by
        unfold lost; rw [sum_range_add]
        exact le_add_of_nonneg_left (sum_nonneg fun k _ => act_nn hY hr hc σ i k (J + n) h)
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => one i
  simpa only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] using h1

/-- **The factor needn't grow as kicks get small.** For long lives `sure` is within `128 / 3 · (1 + c)² (1 + 2 c)` of any agent, whatever `δ`, `L`, `Y` and `m` are; how long hangs on them. -/
theorem ratio_long (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 < δ) (hL : (1 + c) * δ ≤ L - 1 / √m) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {J N : ℕ} (hJ : 0 < J)
    (far : 3 * Y ^ 2 * m ≤ 16 * (1 + 2 * c) * δ ^ 2 * J)
    (long : c * (4 * L ^ 2 + 2 / m) + 2 * (1 + c) * (3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2) * Real.log (N / J)) ≤ δ ^ 2 * J / 2)
    (twice : 1 + 2 * Real.log J ≤ Real.log N) (h₀ : H) (t) :
    said C c δ (dir t) N (b h₀).1 - earn (kicked hY (hr t) Prod.fst (put hδ.le Y)) (sure hδ.le hc (by positivity) hL) N (b h₀, 0, 0) ≤
      128 / 3 * (1 + c) ^ 2 * (1 + 2 * c) * ∫ t, (said C c δ (dir t) N (b h₀).1 - earn (kicked hY (hr t) b nx) σ N h₀) ∂even m + 3 * (1 + c) := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hJ' : (0 : ℝ) < J := Nat.cast_pos.2 hJ
  have l0 : 0 ≤ Real.log J := Real.log_natCast_nonneg J
  have hN : 0 < N := Nat.pos_of_ne_zero fun h => by subst h; simp at twice; linarith
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have hJN : J ≤ N := by exact_mod_cast (Real.log_le_log_iff hJ' hN').1 (by linarith)
  have h1 := floor_long hY hr hb hm hc hδ σ hJ hJN far long h₀
  have h2 := sure_log hY hr hm hc hδ hL t N (b h₀)
  have e1 : Real.log (N / J) = Real.log N - Real.log J := Real.log_div hN'.ne' hJ'.ne'
  have h3 : 1 + Real.log N ≤ 2 * Real.log (N / J) := by rw [e1]; linarith
  have h4 := mul_le_mul_of_nonneg_left h3 (by positivity : 0 ≤ (1 + c) * (m * Y ^ 2 / δ ^ 2))
  have h5 := mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 128 / 3 * (1 + c) ^ 2 * (1 + 2 * c))
  have e2 : 128 / 3 * (1 + c) ^ 2 * (1 + 2 * c) * (m * (3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2) * Real.log (N / J))) = (1 + c) * (m * Y ^ 2 / δ ^ 2) * (2 * Real.log (N / J)) := by field_simp; norm_num
  rw [e2] at h5
  have e3 : (1 + c) / 2 * (6 + 2 * m * Y ^ 2 / δ ^ 2 * (1 + Real.log N)) = 3 * (1 + c) + (1 + c) * (m * Y ^ 2 / δ ^ 2) * (1 + Real.log N) := by ring
  rw [e3] at h2; linarith

/-- `ratio_long` with the `J` found: from some length on, for every agent on every record. -/
theorem ratio_late (hm : 0 < m) (hc : 0 ≤ c) (hδ : 0 < δ) (hL : (1 + c) * δ ≤ L - 1 / √m) : ∀ᶠ N : ℕ in Filter.atTop, ∀ (H : Type*) (b : H → Box (Fin m × Bool) L) (nx : H → Box (Fin m × Bool) (L - δ) → (Fin m × Bool → Bool) × Bool → H), (∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) → ∀ (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) (h₀ : H) (t),
    said C c δ (dir t) N (b h₀).1 - earn (kicked hY (hr t) Prod.fst (put hδ.le Y)) (sure hδ.le hc (by positivity) hL) N (b h₀, 0, 0) ≤
      128 / 3 * (1 + c) ^ 2 * (1 + 2 * c) * ∫ t, (said C c δ (dir t) N (b h₀).1 - earn (kicked hY (hr t) b nx) σ N h₀) ∂even m + 3 * (1 + c) := by
  set a := c * (4 * L ^ 2 + 2 / m)
  set B := 2 * (1 + c) * (3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2)) with hB
  have B0 : 0 < B := by positivity
  have half : Filter.Tendsto (fun N => Nat.sqrt N / 2) Filter.atTop Filter.atTop := Filter.tendsto_atTop_atTop.2 fun q => ⟨(2 * q) * (2 * q), fun N hN => by
    have := Nat.le_sqrt.2 hN; omega⟩
  have big : Filter.Tendsto (fun J : ℕ => 2 * (J : ℝ) + 3) Filter.atTop Filter.atTop := Filter.tendsto_atTop_add_const_right _ _ (Filter.Tendsto.const_mul_atTop two_pos tendsto_natCast_atTop_atTop)
  have small := big.eventually (Real.isLittleO_log_id_atTop.bound (show 0 < δ ^ 2 / (16 * B) by positivity))
  have q1 := (tendsto_natCast_atTop_atTop (R := ℝ)).eventually_ge_atTop (3 * Y ^ 2 * m / (16 * (1 + 2 * c) * δ ^ 2))
  have q2 := (tendsto_natCast_atTop_atTop (R := ℝ)).eventually_ge_atTop ((a + 3 * δ ^ 2 / 8) / (δ ^ 2 / 4))
  filter_upwards [half.eventually (small.and (q1.and (q2.and (Filter.eventually_gt_atTop 0))))] with N hN H b nx hb σ h₀ t
  obtain ⟨g1, g2, g3, g4⟩ := hN
  set J := Nat.sqrt N / 2 with hJ
  have hJ' : (0 : ℝ) < J := Nat.cast_pos.2 g4
  have hJ1 : (1 : ℝ) ≤ J := by exact_mod_cast g4
  have r1 : (2 * J) * (2 * J) ≤ N := Nat.le_sqrt.1 (by omega)
  have r2 : N < (2 * J + 3) * (2 * J + 3) := lt_of_lt_of_le (Nat.sqrt_lt.1 (show Nat.sqrt N < 2 * J + 3 by omega)) le_rfl
  have hN' : (0 : ℝ) < N := by exact_mod_cast lt_of_lt_of_le (by positivity) r1
  have r1' : 2 * (J : ℝ) * (2 * J) ≤ N := by exact_mod_cast r1
  have r2' : (N : ℝ) ≤ (2 * J + 3) * (2 * J + 3) := by exact_mod_cast r2.le
  have l1 : Real.log N ≤ 2 * Real.log (2 * J + 3) := by
    refine (Real.log_le_log hN' r2').trans (le_of_eq ?_); rw [Real.log_mul (by positivity) (by positivity)]; ring
  have l2 : 1 + 2 * Real.log J ≤ Real.log N := by
    refine le_trans ?_ (Real.log_le_log (by positivity) r1')
    rw [Real.log_mul (by positivity) (by positivity), Real.log_mul (by norm_num) hJ'.ne']
    have := Real.one_sub_inv_le_log_of_pos (two_pos (α := ℝ)); norm_num at this; linarith
  have l3 : Real.log (N / J) ≤ Real.log N := Real.log_le_log (by positivity) (div_le_self hN'.le hJ1)
  have g1' : Real.log (2 * J + 3) ≤ δ ^ 2 / (16 * B) * (2 * J + 3) := by
    have := (Real.le_norm_self _).trans g1
    rwa [id, Real.norm_of_nonneg (by positivity)] at this
  refine ratio_long hY hr hb hm hc hδ hL σ g4 ?_ ?_ l2 h₀ t
  · rw [div_le_iff₀ (by positivity)] at g2; linarith
  · rw [div_le_iff₀ (by positivity)] at g3
    have h1 := mul_le_mul_of_nonneg_left (l3.trans (l1.trans (mul_le_mul_of_nonneg_left g1' (by norm_num)))) B0.le
    have e1 : B * (2 * (δ ^ 2 / (16 * B) * (2 * J + 3))) = δ ^ 2 / 8 * (2 * J + 3) := by field_simp; ring
    rw [e1] at h1
    have e2 : 2 * (1 + c) * (3 * Y ^ 2 / (64 * (1 + c) * (1 + 2 * c) * δ ^ 2) * Real.log (N / J)) = B * Real.log (N / J) := by rw [hB]; ring
    change a + _ ≤ _
    rw [e2]; linarith

/-- **Small kicks teach nothing in time.** While `δ² N` is small beside `Y √N`, any agent owes `d Y √N`, kicked or not. -/
theorem floor_small (hb : ∀ h a o, (b (nx h a o)).1 = land δ a.1 o.1) (hm : 0 < m) (hc : 0 ≤ c) (σ : ℕ → H → Box (Fin m × Bool) (L - δ)) {N : ℕ} (hN : (m * Y) ^ 2 ≤ 4 * N)
    (small : c * (4 * L ^ 2 + 2 / m) + (2 * c + 1 / 2) * δ ^ 2 * N ≤ Y * √N / 4) (h) :
    m * Y * √N / (10 * (1 + c)) ≤ ∫ t, (said C c δ (dir t) N (b h).1 - earn (kicked hY (hr t) b nx) σ N h) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hN0 : (0 : ℝ) < N := by have : 0 < (m * Y) ^ 2 := by positivity
                               linarith
  have hs : 0 < √(N : ℝ) := Real.sqrt_pos.2 hN0
  have hs2 : √(N : ℝ) * √N = N := Real.mul_self_sqrt hN0.le
  rw [← all_lost hY hr hb hc]
  have one : ∀ i, Y * √N / (10 * (1 + c)) ≤ lost hY hr b nx σ N h i := fun i => by
    by_contra hlt
    push Not at hlt
    refine absurd hlt (not_lt.2 ?_)
    have h1 := mul_le_mul_of_nonneg_left hlt.le (by linarith : 0 ≤ 2 * (1 + c))
    rw [show 2 * (1 + c) * (Y * √N / (10 * (1 + c))) = Y * √N / 5 by field_simp; norm_num] at h1
    have h2 : m * Y ≤ 2 * √N := by
      refine le_of_sq_le_sq ?_ (by positivity)
      rw [mul_pow 2, Real.sq_sqrt hN0.le]; linarith
    have each : ∀ k ∈ range N, 5 * Y / (3 * √N) / (16 * (1 + c)) ≤ ∫ t, mean (kicked hY (hr t) b nx) σ (lackOn c b σ i t) k N h ∂even m := fun k hk => by
      have hk' : (k : ℝ) ≤ N := by exact_mod_cast (mem_range.1 hk).le
      refine le_trans (le_of_eq ?_) (act_pick hY hr hb hm hc σ (mem_range.1 hk) h i (B := 9 / 20 * (Y * √N)) (by positivity) ?_)
      · rw [min_eq_right]
        · field_simp; norm_num
        · rw [div_le_div_iff₀ (by positivity) hm']; nlinarith [mul_le_mul_of_nonneg_right h2 hY.le]
      · have := mul_le_mul_of_nonneg_left hk' (by positivity : 0 ≤ (2 * c + 1 / 2) * δ ^ 2)
        linarith
    have h3 := sum_le_sum each
    rw [sum_const, card_range, nsmul_eq_mul] at h3
    refine le_trans ?_ h3
    have e1 : (N : ℝ) * (5 * Y / (3 * √N) / (16 * (1 + c))) = 5 * (Y * √N) / (48 * (1 + c)) := by
      rw [show (N : ℝ) * (5 * Y / (3 * √N) / (16 * (1 + c))) = √N * √N * (5 * Y / (3 * √N) / (16 * (1 + c))) by rw [hs2]]; field_simp; norm_num
    rw [e1, div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (mul_nonneg hY.le hs.le) (by linarith : 0 ≤ 1 + c)]
  have h1 := sum_le_sum fun i (_ : i ∈ univ) => one i
  simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
  refine le_trans (le_of_eq ?_) h1; ring

/-! ### What the kicks cost -/

/-- **The kicks aren't free**: who is told `v` earns at most `1 - d δ² / 2` an act. Unkicked it is 1, and who never learns has `1 / 2`. -/
theorem told_kicked (hm : 0 < m) (hc : 0 ≤ c) (t : Fin m → Circle) (n : ℕ) (x : Fin m × Bool → ℝ) : said (1 / 2) c δ (dir t) n x ≤ n * (1 - m * δ ^ 2) := by
  have h1 := sum_dir hm t
  have w : ∀ n : ℕ, n * (δ ^ 2 / 2) ≤ worn c δ n := fun n => by
    induction n with
    | zero => simp [worn]
    | succ n ih => rw [worn]; push_cast; nlinarith [mul_nonneg (pull_ok hc n).1 (sq_nonneg δ)]
  have h2 : ∑ j, (n / 2 * dir t j ^ 2 - pull c n / 2 * (x j - dir t j) ^ 2 - worn c δ n) ≤ ∑ j, (n / 2 * dir t j ^ 2 - n * (δ ^ 2 / 2)) := sum_le_sum fun j _ => by
    have := mul_nonneg (pull_ok hc n).1 (sq_nonneg (x j - dir t j)); linarith [w n]
  have h3 : ∑ j, ((n : ℝ) / 2 * dir t j ^ 2 - n * (δ ^ 2 / 2)) = n / 2 - n * (m * δ ^ 2) := by
    rw [sum_sub_distrib, ← mul_sum, h1]; simp; ring
  rw [h3] at h2
  unfold said; linarith

/-! ### Without kicks a mean never leaves its line -/

variable (hr0 : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Box (Fin m × Bool) (L - 0)) ε, |pays (1 / 2) c (dir t) x.1 y.1 (land 0 y.1 ε)| ≤ Y / 2) {nx0 : H → Box (Fin m × Bool) (L - 0) → (Fin m × Bool → Bool) × Bool → H}

/-- What `v` has across a line that has the direction `w` across it. -/
noncomputable def across (w : Fin m × Bool → ℝ) (t : Fin m → Circle) (i : Fin m) : ℝ := ∑ s, w (i, s) * dir t (i, s)

lemma pays_across (hm : 0 < m) (hc : 0 ≤ c) {w : Fin m × Bool → ℝ} (hw : ∀ i, ∑ s, w (i, s) ^ 2 = 1) (t) (x y : Fin m × Bool → ℝ) (hy : ∀ i, ∑ s, w (i, s) * y (i, s) = 0) :
    pays (1 / 2) c (dir t) x y y ≤ 1 - 1 / 2 * ∑ i, across w t i ^ 2 := by
  have h1 := sum_dir hm t
  have h2 : 0 ≤ ∑ j, c / 2 * (y j - x j) ^ 2 := sum_nonneg fun _ _ => by positivity
  have h4 : ∑ j, (y j - dir t j) ^ 2 = ∑ j, y j ^ 2 - 2 * ∑ j, y j * dir t j + 1 := by
    rw [← h1, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]; exact sum_congr rfl fun j _ => by ring
  have h5 : ∑ i, across w t i ^ 2 ≤ ∑ j, (y j - dir t j) ^ 2 := by
    rw [Fintype.sum_prod_type]
    refine sum_le_sum fun i _ => ?_
    have h6 := sum_mul_sq_le_sq_mul_sq univ (fun s => w (i, s)) (fun s => y (i, s) - dir t (i, s))
    rw [hw, one_mul] at h6
    have h7 : ∑ s, w (i, s) * (y (i, s) - dir t (i, s)) = -across w t i := by simp only [across, mul_sub, sum_sub_distrib, hy]; ring
    rwa [h7, neg_sq] at h6
  simp only [pays, sum_sub_distrib, ← sum_div]; linarith

theorem earn_across (hm : 0 < m) (hc : 0 ≤ c) {w : Fin m × Bool → ℝ} (hw : ∀ i, ∑ s, w (i, s) ^ 2 = 1) (t) {σ : ℕ → H → Box (Fin m × Bool) (L - 0)} {I : H → Prop}
    (hσ : ∀ n h, I h → ∀ i, ∑ s, w (i, s) * (σ n h).1 (i, s) = 0) (hI : ∀ n h o, I h → I (nx0 h (σ n h) o)) : ∀ n h, I h → earn (kicked hY (hr0 t) b nx0) σ n h ≤ n * (1 - 1 / 2 * ∑ i, across w t i ^ 2)
  | 0, _, _ => by simp [earn]
  | n + 1, h, h1 => by
    set E := 1 - 1 / 2 * ∑ i, across w t i ^ 2
    have h2 := sum_le_sum fun o (_ : o ∈ univ) => mul_le_mul_of_nonneg_left (earn_across hm hc hw t hσ hI n (nx0 h (σ n h) o) (hI n h o h1)) ((kicked hY (hr0 t) b nx0).nn h (σ n h) o)
    have h3 := kicked_mean hY (hr0 t) (b := b) (nx := nx0) h (σ n h) fun o => sgn o.2 * Y
    have h4 := pays_across (c := c) hm hc hw t (b h).1 (σ n h).1 (hσ n h h1)
    have h5 : ∑ o, (kicked hY (hr0 t) b nx0).p h (σ n h) o * (sgn o.2 * Y) ≤ E := by
      rw [h3, ← toss_const (k := Fin m × Bool) E]
      refine toss_le fun ε => ?_
      rw [land_zero]; simp only [sgn, ite_true, Bool.false_eq_true, ite_false]
      refine le_trans (le_of_eq ?_) h4; field_simp; ring
    rw [← sum_mul, (kicked hY (hr0 t) b nx0).one, one_mul] at h2
    change _ ≤ (n : ℝ) * E at h2
    rw [earn]
    change ∑ o, (kicked hY (hr0 t) b nx0).p h (σ n h) o * (sgn o.2 * Y + earn (kicked hY (hr0 t) b nx0) σ n (nx0 h (σ n h) o)) ≤ _
    simp only [mul_add, sum_add_distrib]
    push_cast; linarith

/-- Half of `v` lies across, in the mean. -/
lemma across_mean (hm : 0 < m) {w : Fin m × Bool → ℝ} (hw : ∀ i, ∑ s, w (i, s) ^ 2 = 1) : ∫ t, ∑ i, across w t i ^ 2 ∂even m = 1 / 2 := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have cA : ∀ i, Continuous fun t => across w t i ^ 2 := fun i => by
    have h1 := fun s => dir_cont (m := m) (i, s)
    unfold across; fun_prop
  have one : ∀ i, ∫ t, across w t i ^ 2 ∂even m = 1 / (2 * m) := fun i => by
    obtain ⟨u, hu⟩ : ∃ u : Circle, (u : ℂ) = Complex.I := ⟨⟨Complex.I, by simp [Submonoid.unitSphere]⟩, rfl⟩
    have h1 : ∀ t, across w t i ^ 2 + across w (turnBy i u * t) i ^ 2 = 1 / m := fun t => by
      have h2 := dir_on hm t i
      have h3 := hw i
      have e1 : dir (turnBy i u * t) (i, true) = -dir t (i, false) := by simp only [dir, turn_here]; simp [hu, neg_div]
      have e2 : dir (turnBy i u * t) (i, false) = dir t (i, true) := by simp only [dir, turn_here]; simp [hu]
      rw [Fintype.sum_bool] at h3
      simp only [across, Fintype.sum_bool, e1, e2]
      linear_combination (dir t (i, true) ^ 2 + dir t (i, false) ^ 2) * h3 + h2
    have h2 := integral_congr_ae (μ := even m) (Filter.Eventually.of_forall h1)
    have h3 : Continuous fun t => across w (turnBy i u * t) i ^ 2 := (cA i).comp (continuous_const.mul continuous_id)
    rw [integral_add (fine (cA i)) (fine h3), integral_mul_left_eq_self (fun t => across w t i ^ 2) (turnBy i u)] at h2
    simp only [integral_const, probReal_univ, one_smul] at h2
    rw [show (1 : ℝ) / (2 * m) = 1 / m / 2 by field_simp]; linarith
  rw [integral_finsetSum (f := fun i t => across w t i ^ 2) _ fun i _ => fine (cA i)]
  simp only [one, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp

/-- A record of all places it came down at and all it was paid there. -/
noncomputable def logs (h : Box (Fin m × Bool) L × List ((Fin m × Bool → ℝ) × ℝ)) (a : Box (Fin m × Bool) (L - 0)) (o : (Fin m × Bool → Bool) × Bool) : Box (Fin m × Bool) L × List ((Fin m × Bool → ℝ) × ℝ) :=
  (⟨a.1, fun j => by simpa using a.2 j⟩, (a.1, sgn o.2 * Y) :: h.2)

/-- What a ridge fit takes `v` to be is made of the places it came down at, whatever numbers `q` it is fitted to. -/
lemma ridge_span {ι : Type*} (S : Finset ι) (z : ι → Fin m × Bool → ℝ) (q : ι → ℝ) {ρ : ℝ} (hρ : ρ ≠ 0) {g : Fin m × Bool → ℝ} (fit : ρ • g + ∑ i ∈ S, (z i ⬝ᵥ g) • z i = ∑ i ∈ S, q i • z i) : g ∈ Submodule.span ℝ (z '' S) := by
  have h1 : g = ρ⁻¹ • ∑ i ∈ S, (q i - z i ⬝ᵥ g) • z i := by
    simp only [sub_smul, sum_sub_distrib, ← fit, add_sub_cancel_right]
    rw [smul_smul, inv_mul_cancel₀ hρ, one_smul]
  rw [h1]
  exact Submodule.smul_mem _ _ (Submodule.sum_mem _ fun i hi => Submodule.smul_mem _ _ (Submodule.subset_span ⟨i, hi, rfl⟩))

lemma span_across {w : Fin m × Bool → ℝ} {S : Set (Fin m × Bool → ℝ)} (hS : ∀ z ∈ S, ∀ i, ∑ s, w (i, s) * z (i, s) = 0) {g : Fin m × Bool → ℝ} (hg : g ∈ Submodule.span ℝ S) : ∀ i, ∑ s, w (i, s) * g (i, s) = 0 := by
  induction hg using Submodule.span_induction with
  | mem z hz => exact hS z hz
  | zero => simp
  | add x y _ _ hx hy => intro i; simp only [Pi.add_apply, mul_add, sum_add_distrib]; rw [hx, hy, add_zero]
  | smul a x _ hx => intro i; simp only [Pi.smul_apply, smul_eq_mul, mul_left_comm _ a, ← mul_sum]; rw [hx, mul_zero]

/-- **Not kicked, a mean made of the places it saw never leaves the line it began on, wherever that is.** `g` is any guess in the span of the start and of the places seen: ridge, a filter with one prior weight for all directions, least squares of least length, gradient steps from nought. In the mean it loses a quarter of all there is, for every `N`. -/
theorem on_line (hm : 0 < m) (hc : 0 ≤ c) (x₀ : Box (Fin m × Bool) L) {g : List ((Fin m × Bool → ℝ) × ℝ) → Fin m × Bool → ℝ} (hg : ∀ l, g l ∈ Submodule.span ℝ (insert x₀.1 {z | ∃ r, (z, r) ∈ l}))
    {σ : ℕ → Box (Fin m × Bool) L × List ((Fin m × Bool → ℝ) × ℝ) → Box (Fin m × Bool) (L - 0)} (hσ : ∀ n h, (σ n h).1 = best c n h.1.1 (g h.2)) (N : ℕ) :
    N / 4 - c * (2 * m * L ^ 2 + 1) ≤ ∫ t, (said (1 / 2) c 0 (dir t) N x₀.1 - earn (kicked hY (hr0 t) Prod.fst (logs (Y := Y))) σ N (x₀, [])) ∂even m := by
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  obtain ⟨w, hw, hx⟩ : ∃ w : Fin m × Bool → ℝ, (∀ i, ∑ s, w (i, s) ^ 2 = 1) ∧ ∀ i, ∑ s, w (i, s) * x₀.1 (i, s) = 0 := by
    have : ∀ i : Fin m, ∃ q : Bool → ℝ, ∑ s, q s ^ 2 = 1 ∧ ∑ s, q s * x₀.1 (i, s) = 0 := fun i => by
      set p := x₀.1 (i, true); set q := x₀.1 (i, false)
      by_cases h : p ^ 2 + q ^ 2 = 0
      · have h1 : p = 0 := by nlinarith [sq_nonneg p, sq_nonneg q]
        have h2 : q = 0 := by nlinarith [sq_nonneg p, sq_nonneg q]
        exact ⟨fun s => if s then 1 else 0, by simp, by simp; exact h1⟩
      · have h3 : 0 < p ^ 2 + q ^ 2 := lt_of_le_of_ne (by positivity) (Ne.symm h)
        have h4 := Real.sq_sqrt h3.le
        have h5 := Real.sqrt_pos.2 h3
        refine ⟨fun s => if s then -q / √(p ^ 2 + q ^ 2) else p / √(p ^ 2 + q ^ 2), ?_, ?_⟩
        · simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false, div_pow, h4]; field_simp; ring
        · simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]; ring
    choose q h1 h2 using this
    exact ⟨fun j => q j.1 j.2, h1, h2⟩
  have hσV : ∀ n (h : Box (Fin m × Bool) L × List ((Fin m × Bool → ℝ) × ℝ)), ((∀ i, ∑ s, w (i, s) * x₀.1 (i, s) = 0) ∧ (∀ i, ∑ s, w (i, s) * h.1.1 (i, s) = 0) ∧ ∀ z r, (z, r) ∈ h.2 → ∀ i, ∑ s, w (i, s) * z (i, s) = 0) → ∀ i, ∑ s, w (i, s) * (σ n h).1 (i, s) = 0 := fun n h hh i => by
    have h1 := span_across (w := w) (fun z hz => by
      rcases hz with rfl | ⟨r, hz⟩
      · exact hh.1
      · exact hh.2.2 z r hz) (hg h.2) i
    have h2 : ∀ s, w (i, s) * (σ n h).1 (i, s) = (1 + pull c n) / (1 + pull c n + c) * (w (i, s) * g h.2 (i, s)) + c / (1 + pull c n + c) * (w (i, s) * h.1.1 (i, s)) := fun s => by rw [hσ]; unfold best; ring
    simp only [h2, sum_add_distrib, ← mul_sum]; rw [h1, hh.2.1 i]; ring
  have h1 : ∀ t, earn (kicked hY (hr0 t) Prod.fst (logs (Y := Y))) σ N (x₀, []) ≤ N * (1 - 1 / 2 * ∑ i, across w t i ^ 2) := fun t =>
    earn_across hY hr0 hm hc hw t (I := fun h => (∀ i, ∑ s, w (i, s) * x₀.1 (i, s) = 0) ∧ (∀ i, ∑ s, w (i, s) * h.1.1 (i, s) = 0) ∧ ∀ z r, (z, r) ∈ h.2 → ∀ i, ∑ s, w (i, s) * z (i, s) = 0) hσV (fun n h o hh => ⟨hx, hσV n h hh, fun z r hz => by
      rcases List.mem_cons.1 hz with e | e
      · rw [(Prod.mk.inj e).1]; exact hσV n h hh
      · exact hh.2.2 z r e⟩) N (x₀, []) ⟨hx, hx, by simp⟩
  have h2 : ∀ t, N - c * (2 * m * L ^ 2 + 1) ≤ said (1 / 2) c 0 (dir t) N x₀.1 := fun t => by
    have h3 := sum_dir hm t
    have h4 := sum_le_sum fun i (_ : i ∈ univ) => stray_start hm t x₀ i
    simp only [stray, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at h4
    rw [← Fintype.sum_prod_type (f := fun j : Fin m × Bool => (x₀.1 j - dir t j) ^ 2), show (m : ℝ) * (4 * L ^ 2 + 2 / m) = 4 * m * L ^ 2 + 2 by field_simp] at h4
    have h5 := mul_le_mul (pull_ok hc N).2 h4 (sum_nonneg fun _ _ => sq_nonneg _) hc
    simp only [said, worn_zero, sub_zero, sum_sub_distrib, ← mul_sum, h3]; linarith
  have cA : Continuous fun t => ∑ i, across w t i ^ 2 := continuous_finsetSum _ fun i _ => by
    have h1 := fun s => dir_cont (m := m) (i, s)
    unfold across; fun_prop
  have cE : Continuous fun t => said (1 / 2) c 0 (dir t) N x₀.1 - earn (kicked hY (hr0 t) Prod.fst (logs (Y := Y))) σ N (x₀, []) := by
    have e : (fun t => said (1 / 2) c 0 (dir t) N x₀.1 - earn (kicked hY (hr0 t) Prod.fst (logs (Y := Y))) σ N (x₀, [])) = fun t => ∑ i, ∑ k ∈ range N, mean (kicked hY (hr0 t) Prod.fst (logs (Y := Y))) σ (lackOn c Prod.fst σ i t) k N (x₀, []) := by
      funext t
      refine (lacks hY (hr0 t) (b := Prod.fst) (nx := logs (Y := Y)) (fun h a o => by simp [logs, land_zero]) hc σ N (x₀, [])).trans ?_
      rw [toll_mean]
      rw [sum_comm]; simp only [← mean_sum]; refine sum_congr rfl fun k _ => ?_
      congr 1; funext n h; exact lack_all c Prod.fst σ t n h
    rw [e]; exact continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun k _ => mean_cont hY hr0 σ (lackOn_cont σ i) k N _
  have h3 := integral_mono (μ := even m) (fine (F := fun t => N / 2 * ∑ i, across w t i ^ 2 + -(c * (2 * m * L ^ 2 + 1))) ((continuous_const.mul cA).add continuous_const)) (fine cE) fun t => by
    simp only; linarith [h1 t, h2 t]
  rw [integral_add (f := fun t => N / 2 * ∑ i, across w t i ^ 2) (g := fun _ => -(c * (2 * m * L ^ 2 + 1))) (fine (continuous_const.mul cA)) (integrable_const _), integral_const_mul, across_mean hm hw] at h3
  simp only [integral_const, probReal_univ, one_smul] at h3
  linarith
end Prior
end Checks
end NearBestMoves
end Bamdp

#print axioms Bamdp.NearBestMoves.Checks.strays
#print axioms Bamdp.NearBestMoves.Checks.act_floor
#print axioms Bamdp.NearBestMoves.Checks.floor_long
#print axioms Bamdp.NearBestMoves.Checks.ratio_long
#print axioms Bamdp.NearBestMoves.Checks.ratio_late
#print axioms Bamdp.NearBestMoves.Checks.floor_small
#print axioms Bamdp.NearBestMoves.Checks.told_kicked
#print axioms Bamdp.NearBestMoves.Checks.ridge_span
#print axioms Bamdp.NearBestMoves.Checks.on_line
