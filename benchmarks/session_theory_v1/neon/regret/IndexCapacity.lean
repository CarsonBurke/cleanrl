import IndexLogFloor

/-!
# The price of too few retained signs

Item 311. Integrate the naming bound on the adaptive transcript and
charge it in units of pay. The comparison reader knows which sign to use.
All earlier messages and labels can still be used at the next round.

The cap on the square root in the proof is the point where the naming
bound ceases to be positive. It imposes no cut on a learner.
-/

namespace IndexCapacity
open Finset Real IndexNews IndexHistory
noncomputable section

private def x (a b : ℝ) (t : ℕ) := min a (√(t * b))

def area (a b : ℝ) (t : ℕ) :=
  (3*a*x a b t^2 - 2*x a b t^3)/(3*b)

/-- Integrate the lower bound by a finite difference. -/
private theorem step {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) (t : ℕ) :
    area a b (t+1) - area a b t ≤ a - x a b t := by
  have hx : 0 ≤ x a b t := le_min ha (sqrt_nonneg _)
  have hy : 0 ≤ x a b (t+1) := le_min ha (sqrt_nonneg _)
  have hm : x a b (t+1)^2 - x a b t^2 ≤ b := by
    have hb' : 0 ≤ (t:ℝ) * b := by positivity
    unfold x
    rcases le_total a (√(t * b)) with h | h
    · rw [min_eq_left h, min_eq_left (h.trans (sqrt_le_sqrt (by push_cast; linarith)))]
      simpa using hb.le
    rw [min_eq_right h, sq_sqrt hb']
    have hu : (min a (√((↑(t+1):ℝ) * b)))^2 ≤ (↑(t+1):ℝ)*b :=
      (sq_le_sq₀ hy (sqrt_nonneg _)).mpr (min_le_right _ _) |>.trans_eq
        (sq_sqrt (by positivity))
    push_cast at hu ⊢
    linarith
  have h₁ := mul_le_mul_of_nonneg_left hm
    (sub_nonneg.mpr (show x a b t ≤ a from min_le_left _ _))
  have h₂ := mul_nonneg (sq_nonneg (x a b (t+1) - x a b t))
    (show 0 ≤ 2*x a b (t+1) + x a b t by positivity)
  rw [area, area, ← sub_div, div_le_iff₀ (by positivity : 0 < 3*b)]
  linarith only [h₁, h₂]

theorem area_full {a b : ℝ} {t : ℕ} (ha : 0 ≤ a) (h : a^2 ≤ t*b) :
    area a b t = a^3/(3*b) := by
  have he := (sqrt_le_sqrt h)
  rw [sqrt_sq ha] at he
  unfold area x
  rw [min_eq_left he]
  ring

def rate (ρ : ℝ) (R N : ℕ) : ℝ := price ρ * R * log 2 / (2*N)

private theorem price_pos {ρ : ℝ} (hρ : 0 < ρ) (hr : ρ < 1) : 0 < price ρ := by
  exact neg_pos.mpr (log_neg (by nlinarith) (by nlinarith))

variable {I W : Type*} [Fintype I] [DecidableEq I] [Nonempty I] [Fintype W]
  [DecidableEq W] {R : ℕ} {ρ : ℝ}

theorem cumulative (hρ : 0 < ρ) (hr : ρ < 1) (hR : 0 < R) (n : ℕ)
    (T : ∀ t, Tree I W R t) (C : ∀ t, Tape W t → Channel I W)
    (act : ∀ t, Tape W t → W → ℝ) :
    ρ^2/2 * area (1 - 1/Fintype.card I) (rate ρ R (Fintype.card I)) n ≤
      ∑ t ∈ range n, (T t).excess ρ (C t) (act t) := by
  let N := Fintype.card I
  let a := (1:ℝ) - 1/N
  let b := rate ρ R N
  have hN : 1 ≤ (N:ℝ) := by exact_mod_cast (Fintype.card_pos (α := I))
  have ha : 0 ≤ a := sub_nonneg.mpr ((div_le_one (by linarith)).mpr hN)
  have hb : 0 < b := by
    have := price_pos hρ hr
    have hl := log_pos (by norm_num : (1:ℝ) < 2)
    unfold b rate N
    positivity
  have hh (t : ℕ) : ρ^2/2 * (area a b (t+1) - area a b t) ≤
      (T t).excess ρ (C t) (act t) := by
    refine (mul_le_mul_of_nonneg_left (step ha hb t) (by positivity : 0 ≤ ρ^2/2)).trans ?_
    refine le_trans ?_ ((T t).posterior_floor hρ.le hr (C t) (act t))
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    have h₀ := IndexLogFloor.accuracy_le_one (T t) hρ.le hr _
      ((T t).posterior_nonneg hρ.le hr) ((T t).posterior_total ρ)
    have h₁ := (T t).naming hρ.le hr _ ((T t).posterior_nonneg hρ.le hr)
      ((T t).posterior_total ρ)
    have ht : (t:ℝ)*price ρ*R*log 2/(2*Fintype.card I) = t*b := by
      unfold b rate N
      ring
    rw [ht] at h₁
    unfold x
    rw [sub_le_comm, le_min_iff]
    constructor
    · linarith only [h₀]
    · unfold a N
      linarith only [h₁]
  have hf := sum_le_sum (s := range n) fun t _ => hh t
  rw [← mul_sum, sum_range_sub] at hf
  have he : area a b 0 = 0 := by simp [area, x, min_eq_right ha]
  rw [he, sub_zero] at hf
  exact hf

private theorem log_two_le : log (2:ℝ) ≤ 694/1000 := by
  apply (log_le_iff_le_exp (by norm_num)).mpr
  refine le_trans ?_ (sum_le_exp_of_nonneg (by norm_num : (0:ℝ) ≤ 694/1000) 7)
  norm_num [sum_range_succ, Nat.factorial]

private theorem price_half : price (1/2) ≤ 2877/10000 := by
  have he : price (1/2) = log (4/3) := by
    rw [price, ← log_inv]
    norm_num
  rw [he]
  apply (log_le_iff_le_exp (by norm_num)).mpr
  refine le_trans ?_ (sum_le_exp_of_nonneg (by norm_num : (0:ℝ) ≤ 2877/10000) 6)
  norm_num [sum_range_succ, Nat.factorial]

private theorem constant {r : ℝ} (h₀ : 0 < r) (h₁ : r ≤ 1/2) :
    (417:ℝ)/1000 ≤ r^2 / (3 * price r * log 2) := by
  have hp := price_pos h₀ (by linarith)
  have hl := log_pos (by norm_num : (1:ℝ) < 2)
  have hc := price_le (ρ := 1/2) (m := 2*r) (by norm_num) (by norm_num)
    (by rw [abs_of_pos (by positivity)]; linarith)
  rw [show 1 / 2 * (2 * r) = r by ring] at hc
  have hu := hc.trans (mul_le_mul_of_nonneg_right price_half (sq_nonneg _))
  apply (le_div_iff₀ (by positivity : 0 < 3 * price r * log 2)).mpr
  linarith only [mul_le_mul hu log_two_le hl.le (by positivity), sq_nonneg r]

/-- The constant .417 is uniform in 0 < ρ ≤ 1/2. The required life
length depends on the strength of the effect. -/
theorem long_life (hρ : 0 < ρ) (hr : ρ ≤ 1/2) (hR : 0 < R)
    {n : ℕ} (hn : (1-1/(Fintype.card I : ℝ))^2 ≤ n * rate ρ R (Fintype.card I))
    (T : ∀ t, Tree I W R t) (C : ∀ t, Tape W t → Channel I W)
    (act : ∀ t, Tape W t → W → ℝ) :
    417/1000 * (Fintype.card I / (R:ℝ)) * (1-1/Fintype.card I)^3 ≤
      ∑ t ∈ range n, (T t).excess ρ (C t) (act t) := by
  have hN : 1 ≤ (Fintype.card I : ℝ) := by exact_mod_cast (Fintype.card_pos (α := I))
  have ha : 0 ≤ (1:ℝ) - 1 / Fintype.card I :=
    sub_nonneg.mpr ((div_le_one (by linarith)).mpr hN)
  refine le_trans ?_ (cumulative hρ (by linarith) hR n T C act)
  rw [area_full ha hn]
  refine le_trans
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      (constant hρ hr) (by positivity : 0 ≤ (Fintype.card I : ℝ) / R))
      (pow_nonneg ha 3)) ?_
  unfold rate
  apply le_of_eq
  simp only [div_eq_mul_inv, mul_inv_rev, inv_inv]
  ring

end
end IndexCapacity

#print axioms IndexCapacity.area_full
#print axioms IndexCapacity.cumulative
#print axioms IndexCapacity.long_life
