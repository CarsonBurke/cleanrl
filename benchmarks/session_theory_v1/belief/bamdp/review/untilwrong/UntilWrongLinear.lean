import BamdpLinearBody

/-!
# A reading of `BamdpLinearBody`: what beliefs know, and what a life tells

* `peaks_miss`, `peaks_cost`: a belief that is the same with circle `i` turned half round (two peaks, however sharp). No record with `P > 5 / 2 · m Y²` fits it, and whoever acts next loses `cares / m` there. `Knows` is about all turns, small ones too, so `T` is as large as the peaks are sharp, and the floor at `T` falls to nought while the loss doesn't. So one coverage a circle doesn't say what a belief is worth; it does for beliefs with one peak, as wide as `T` says.
* `later_no_less`: `later` with its telling cut off where nothing is left to tell (`common ≥ 0`). `later` itself charges places along `v` in proportion to their number.
* `along`: what a place `α v + e` tells of a turn of size `η` is `α² η² / 2` and `2 |e|² η`: the part along `v` in the second order only.
* `later_bends`: so if what a life tells is at most `A η² + B η`, the floor for the rest stands at coverage `2 m Y² + 10 / 3 · Y √A + 8 / 3 · B`. `J` places along `v` at `α` count as `Y α √J`, not as `J α²`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace LinearBody
namespace Checks
open Ladder LossyMemory Account HeldPlan NearBest NearBestMoves OnePrice
open MeasureTheory

variable {m : ℕ} {W O : Type} {H : Type*} [Fintype W] [Nonempty W] [Fintype O] {D : Law m} {L Y : ℝ} {δ s : Fin m → ℝ}
  (hY : 0 < Y) (hr : ∀ (t : Fin m → Circle) (x : Box (Fin m × Bool) L) (y : Act m L δ) ε, |D.pays (dir t) x.1 y.1 (lands δ y.1 ε)| ≤ Y / 2)
  {b : H → Box (Fin m × Bool) L} {nx : H → (W → Act m L δ) → W × (Fin m × Bool → Bool) × Bool → H}

/-! ### Two peaks -/

section Peaks
variable {i : Fin m} {u : Circle} {g : (Fin m → Circle) → ℝ}

lemma half_round (hu : (u : ℂ) = -1) (t : Fin m → Circle) (c : Bool) : dir (turnBy i u * t) (i, c) = -dir t (i, c) := by
  simp only [dir, turn_here, Circle.coe_mul, hu]
  cases c <;> simp [neg_div]

/-- Read in two worlds at once, a square about any point holds the size of what is hidden. -/
lemma both_peaks (hm : 0 < m) (hu : (u : ℂ) = -1) (cg : Continuous g) (g0 : ∀ t, 0 ≤ g t) (g1 : ∫ t, g t ∂even m = 1) (same : ∀ t, g (turnBy i u * t) = g t) (y : Bool → ℝ) (β : ℝ) :
    β ^ 2 / m ≤ ∫ t, g t * ∑ c, (y c - β * dir t (i, c)) ^ 2 ∂even m := by
  have hd := fun c => dir_cont (m := m) (i, c)
  have cF : Continuous fun t => g t * ∑ c, (y c - β * dir t (i, c)) ^ 2 := by fun_prop
  have h1 := integral_mul_left_eq_self (μ := even m) (fun t => g t * ∑ c, (y c - β * dir t (i, c)) ^ 2) (turnBy i u)
  have h2 : ∫ t, 2 * β ^ 2 / m * g t ∂even m ≤ ∫ t, (g t * ∑ c, (y c - β * dir t (i, c)) ^ 2 + g (turnBy i u * t) * ∑ c, (y c - β * dir (turnBy i u * t) (i, c)) ^ 2) ∂even m := by
    refine integral_mono (fine (continuous_const.mul cg)) ((fine cF).add (fine (turned cF (turnBy i u)))) fun t => ?_
    have h3 := dir_on hm t i
    simp only [same, half_round hu, Fintype.sum_bool]
    have h4 : 2 * β ^ 2 / m = 2 * β ^ 2 * (dir t (i, true) ^ 2 + dir t (i, false) ^ 2) := by rw [h3]; ring
    rw [h4, ← mul_add, mul_comm]
    exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (y true), sq_nonneg (y false)]) (g0 t)
  rw [integral_const_mul, g1, integral_add (fine cF) (fine (turned cF (turnBy i u))), h1] at h2
  have : 2 * β ^ 2 / m * 1 = 2 * (β ^ 2 / m) := by ring
  linarith

/-- **No record of any coverage beyond the start's fits it.** -/
theorem peaks_miss (hm : 0 < m) (hu : (u : ℂ) = -1) (cg : Continuous g) (g0 : ∀ t, 0 ≤ g t) (g1 : ∫ t, g t ∂even m = 1) (same : ∀ t, g (turnBy i u * t) = g t) (r : Rec m L) (hP : 0 < r.2.1 i)
    (out : ∫ t, g t * OnePrice.miss (dir t) i r ∂even m ≤ 5 / 2 * Y ^ 2 * r.2.1 i) : r.2.1 i ≤ 5 / 2 * m * Y ^ 2 := by
  have h := (both_peaks hm hu cg g0 g1 same (fun c => r.2.2 (i, c)) (r.2.1 i)).trans out
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  rw [div_le_iff₀ hm'] at h
  exact le_of_mul_le_mul_right (by linarith : r.2.1 i * r.2.1 i ≤ 5 / 2 * m * Y ^ 2 * r.2.1 i) hP

/-- **Whoever acts on it loses as much as one who knows nothing**, however sharp the peaks. The equation has `cares · Y² / (2 m Y² + T)` for this act. -/
theorem peaks_cost (hm : 0 < m) (hu : (u : ℂ) = -1) (cg : Continuous g) (g0 : ∀ t, 0 ≤ g t) (g1 : ∫ t, g t ∂even m = 1) (same : ∀ t, g (turnBy i u * t) = g t) (σ : ℕ → H → W → Act m L δ) (n) (h : H) :
    D.cares i n / m ≤ ∫ t, g t * lackOn D b σ i (dir t) n h ∂even m := by
  have ht := D.den_pos i n
  set T := D.q i + D.stay i n + D.ρ i with hT
  set β := D.lead i n / T with hβ
  have e : ∀ t, g t * lackOn D b σ i (dir t) n h = lot fun w => D.toil i n * (g t * ∑ c, (((σ n h w).1 (i, c) - D.ρ i * D.a i * (b h).1 (i, c) / T) - β * dir t (i, c)) ^ 2) := fun t => by
    rw [lackOn, ← lot_mul]; congr 1; funext w
    have : ∀ c, (σ n h w).1 (i, c) - D.best n (b h).1 (dir t) (i, c) = ((σ n h w).1 (i, c) - D.ρ i * D.a i * (b h).1 (i, c) / T) - β * dir t (i, c) := fun c => by simp only [Law.best, hβ, ← hT]; ring
    simp only [this]; ring
  have hd := fun c => dir_cont (m := m) (i, c)
  simp only [e, lot]
  rw [integral_finsetSum _ fun w _ => fine (by fun_prop)]
  simp only [integral_const_mul]
  have h1 : D.cares i n / m = lot fun _ : W => D.toil i n * (β ^ 2 / m) := by rw [lot_const, Law.cares, Law.toil, hβ, ← hT]; field_simp
  rw [h1]
  exact lot_le fun w => mul_le_mul_of_nonneg_left (both_peaks hm hu cg g0 g1 same _ β) (D.toil_nonneg i n)
end Peaks

/-! ### What a life tells -/

/-- `later`, its telling cut off at all there is to tell. -/
theorem later_no_less (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (σ : ℕ → H → W → Act m L δ) (N i) {T : ℝ} (hT0 : 0 ≤ T) (hs : 1 / (m * D.t i ^ 2) ≤ s i) : ∀ J {O : Type} [Fintype O] {g : O → (Fin m → Circle) → ℝ}, Beliefs g → ∀ (h : O → H),
    (∀ u : Circle, 1 / 2 - T / (8 * Y ^ 2) * (‖(u : ℂ) - 1‖ ^ 2 / m) ≤ max 0 (common g i u - (∑ o, ∫ t, g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) j (N + J) (h o) ∂even m) / (3 * Y ^ 2))) →
    U D s δ Y i N (2 * m * Y ^ 2 + T) ≤ times (D.k i) * ∑ o, ∫ t, g o t * ∑ j ∈ range N, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) (j + J) (N + J) (h o) ∂even m
  | 0, O, _, g, hg, h, hT => by
    have c0 : ∀ u, 0 ≤ common g i u := fun u => sum_nonneg fun o _ => integral_nonneg fun t => har_nonneg (hg.nn _ _) (hg.nn _ _)
    have := circle_owes hY hr hb hm hg h σ N i hT0 (fun u => (hT u).trans (max_le (c0 u) (by simp))) hs
    simpa only [toll_mean, add_zero] using this
  | J + 1, O, _, g, hg, h, hT => by
    have h1 := later_no_less hb hm σ N i hT0 hs J (onward_beliefs (b := b) (nx := nx) hY hr hg h (σ (N + J))) (fun o => nx (h o.1) (σ (N + J) (h o.1)) o.2) fun u => by
      rw [pushes hY hr hg h σ (lies_cont σ i u) (N + J) (range J) fun j => j]
      have h2 := told (b := b) (nx := nx) hY hr hg h σ (N + J) i u
      refine (hT u).trans (max_le_max le_rfl ?_)
      have e : ∑ o, ∫ t, g o t * ∑ j ∈ range (J + 1), mean (life hY (hr t) b nx) σ (lies σ i u t) j (N + (J + 1)) (h o) ∂even m =
          ∑ o, ∫ t, g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) (j + 1) (N + J + 1) (h o) ∂even m + ∑ o, ∫ t, g o t * lies σ i u t (N + J) (h o) ∂even m := by
        rw [← sum_add_distrib]; refine sum_congr rfl fun o _ => ?_
        refine Eq.trans ?_ (integral_add (f := fun t => g o t * ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) (j + 1) (N + J + 1) (h o)) (g := fun t => g o t * lies σ i u t (N + J) (h o)) (fine ((hg.cont o).mul (continuous_finsetSum _ fun j _ => life_cont hY hr σ (lies_cont σ i u) _ _ _))) (fine ((hg.cont o).mul (lies_cont σ i u _ _))))
        congr 1; funext t; rw [← mul_add, sum_range_succ']; rfl
      rw [e, add_div]; linarith
    rwa [pushes hY hr hg h σ (on_cont σ i) (N + J) (range N) fun j => j + J] at h1

/-- A place along `v` tells of a turn in the second order only. -/
lemma along {v v' : Fin m × Bool → ℝ} {i : Fin m} {η : ℝ} (mid : ∑ c, (v (i, c) + v' (i, c)) * (v (i, c) - v' (i, c)) = 0) (hη : ∑ c, (v (i, c) - v' (i, c)) ^ 2 = η) (z : Fin m × Bool → ℝ) (α : ℝ) :
    acr v v' i z ^ 2 ≤ α ^ 2 * η ^ 2 / 2 + 2 * (∑ c, (z (i, c) - α * v (i, c)) ^ 2) * η := by
  have h1 := sum_mul_sq_le_sq_mul_sq univ (fun c => z (i, c) - α * v (i, c)) (fun c => v (i, c) - v' (i, c))
  rw [hη] at h1
  set E := ∑ c, (z (i, c) - α * v (i, c)) * (v (i, c) - v' (i, c)) with hE
  have e : acr v v' i z = α * (η / 2) + E := by
    rw [acr, hE, ← hη]; simp only [Fintype.sum_bool] at mid ⊢; linear_combination α / 2 * mid
  rw [e]; nlinarith [sq_nonneg (α * (η / 2) - E)]

/-- Half at most is there to be told: so what goes as the square of a turn is worth its root. -/
lemma bends {A B Y η : ℝ} (hY : 0 < Y) (hA : 0 ≤ A) (hB : 0 ≤ B) (hη : 0 ≤ η) : 1 / 2 - (10 / 3 * Y * √A + 8 / 3 * B) / (8 * Y ^ 2) * η ≤ max 0 (1 / 2 - (A * η ^ 2 + B * η) / (3 * Y ^ 2)) := by
  set x := √A * η / Y with hx
  have hx0 : 0 ≤ x := by positivity
  have h1 : A * η ^ 2 = x ^ 2 * Y ^ 2 := by rw [hx]; field_simp; rw [Real.sq_sqrt hA]; ring
  have e1 : (10 / 3 * Y * √A + 8 / 3 * B) / (8 * Y ^ 2) * η = 5 / 12 * x + B * η / (3 * Y ^ 2) := by rw [hx]; field_simp; ring
  have e2 : (A * η ^ 2 + B * η) / (3 * Y ^ 2) = x ^ 2 / 3 + B * η / (3 * Y ^ 2) := by rw [h1]; field_simp
  have hB' : 0 ≤ B * η / (3 * Y ^ 2) := by positivity
  rw [e1, e2]
  rcases le_total x (5 / 4) with h | h
  · exact le_max_of_le_right (by nlinarith)
  · exact le_max_of_le_left (by linarith)

/-- **The floor for the rest of a life**, at what its places told by the size of the turn. -/
theorem later_bends (hb : ∀ h a o, (b (nx h a o)).1 = lands δ (a o.1).1 o.2.1) (hm : 0 < m) (σ : ℕ → H → W → Act m L δ) (N J i) (hs : 1 / (m * D.t i ^ 2) ≤ s i) (h : H) {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (tell : ∀ u : Circle, ∫ t, ∑ j ∈ range J, mean (life hY (hr t) b nx) σ (lies σ i u t) j (N + J) h ∂even m ≤ A * (‖(u : ℂ) - 1‖ ^ 2 / m) ^ 2 + B * (‖(u : ℂ) - 1‖ ^ 2 / m)) :
    U D s δ Y i N (2 * m * Y ^ 2 + (10 / 3 * Y * √A + 8 / 3 * B)) ≤ times (D.k i) * ∫ t, ∑ j ∈ range N, mean (life hY (hr t) b nx) σ (lackOn D b σ i (dir t)) (j + J) (N + J) h ∂even m := by
  have h1 := later_no_less hY hr hb hm σ N i (T := 10 / 3 * Y * √A + 8 / 3 * B) (by positivity) hs J even_beliefs (fun _ => h) fun u => by
    refine (bends hY hA hB (by positivity)).trans (max_le_max le_rfl ?_)
    have h2 := div_le_div_of_nonneg_right (tell u) (by positivity : 0 ≤ 3 * Y ^ 2)
    have h3 := even_knows Y i u
    simp only [zero_div, zero_mul, sub_zero] at h3
    simp only [Fintype.univ_unit, sum_singleton, one_mul]; linarith
  simpa only [Fintype.univ_unit, sum_singleton, one_mul] using h1

end Checks
end LinearBody
end Bamdp

#print axioms Bamdp.LinearBody.Checks.peaks_miss
#print axioms Bamdp.LinearBody.Checks.peaks_cost
#print axioms Bamdp.LinearBody.Checks.later_no_less
#print axioms Bamdp.LinearBody.Checks.along
#print axioms Bamdp.LinearBody.Checks.bends
#print axioms Bamdp.LinearBody.Checks.later_bends
