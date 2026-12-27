import BamdpHangTogether

/-!
# From wholly fresh draws to a course that pays, with a floor on what is shown

`BamdpHangTogether.takes_hold` lets each draw's own part, in the act it is drawn for, be learned as well. Then what is kept is a size with nothing of its own to show, and in the reader's runs, with use learned too, that part shrank before use had caught up and looking died. Here an act is what a Gaussian head with memory gives: the size `e^l` times a fresh draw AND whatever it leans on earlier ones. The draw's own part stays 1, so what is shown is at least the size.

* `takes_hold`: all draws, each leant on at the later turns `free j`, the leans and `l` following the slope of the return. Let `q` be a way over the turns that lean on draw `k` which pays, `μ > 0`, and `β` the square of the slope along it at the start. Then `l` never falls by more than `(r / 4μ) ((d + β/μ) log (1 + dμ/β) - d)`, `d` what a life of fresh draws loses at size one, and what is brought at size one, `E`, is at least `-d + (Z - β) / μ`, `Z` the square of that slope, which never falls.
* `floor`: the sum behind it.

**Reading.** Begun with no lean at all, in the gap where fresh draws only lose, following the slope finds the course the body rewards before the size is gone, and how much can go first is known: more, the nearer to not paying. The fresh part isn't a floor put in: its size `e^l` is free to fall, and does if no way pays.

In numbers, 20 turns, `r = 1/20`, all draws, four prices across the gap, a body that keeps all and one that forgets at .9: `l` fell by between .04 and 4.50, beside bounds of .10 to 6.18, never past one, and then rose. With use learned as well, from none and at a tenth of the leans' pace, it fell by .3 to 7.0 and rose in all 8.

## Limits

* `b` stands still: use already reads the news. Use learned too is `BamdpUseFromNone`.
* One size shared by all draws is structure put in, and can die where a size for each lives. With `J` one draw this gives each its own.
* `q` must pay over the turns that lean, without the draw's own, and `β` mustn't be nought. For a body with no negative parts it isn't, where the lean is on more than nothing (not shown).
* Exact slopes, small departures, a linear body. Noise in the slope of `l` isn't here.
* That `Z` grows without end is by `Z' = 4 μ e^l Z` and `l` having a floor; it isn't stated.
-/

namespace Bamdp
namespace FromFresh

open Finset Matrix HangTogether

/-- The sum behind it: `E` what is brought at size one, `Z` the square of the pull along a way that pays. -/
theorem floor {l E Z E' : ℝ → ℝ} {r μ d β : ℝ} (r0 : 0 ≤ r) (μ0 : 0 < μ) (d0 : 0 ≤ d) (β0 : 0 < β)
    (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * (Real.exp (l t) * E t)) t) (dE : ∀ t, 0 ≤ t → HasDerivAt E (E' t) t) (grows : ∀ t, 0 ≤ t → 4 * Real.exp (l t) * Z t ≤ E' t)
    (dZ : ∀ t, 0 ≤ t → HasDerivAt Z (4 * μ * Real.exp (l t) * Z t) t) (E0 : -d ≤ E 0) (Z0 : Z 0 = β) {t : ℝ} (t0 : 0 ≤ t) :
    l 0 - r / (4 * μ) * ((d + β / μ) * Real.log (1 + d * μ / β) - d) ≤ l t ∧ -d + (Z t - β) / μ ≤ E t ∧ β ≤ Z t := by
  have hZ : ∀ x, 0 ≤ x → β ≤ Z x := fun x hx => by
    -- `Z` can't fall while it is above nought
    refine InRatio.stays (f := Z) (v := 0) β0 dZ Z0.ge (fun y _ p _ => ?_) hx
    have := Real.exp_pos (l y)
    positivity
  have hE : ∀ x, 0 ≤ x → -d + (Z x - β) / μ ≤ E x := fun x hx => by
    have := OffTheEdge.stays (f := fun y => E y - Z y / μ) (m := -d - β / μ) (fun y hy => (dE y hy).sub ((dZ y hy).div_const μ)) (by simp only [Z0]; linarith) (fun y hy _ => by
      have : 4 * μ * Real.exp (l y) * Z y / μ = 4 * Real.exp (l y) * Z y := by field_simp
      rw [this]; linarith [grows y hy]) hx
    rw [sub_div]; linarith
  refine ⟨?_, hE t t0, hZ t t0⟩
  set D := d + β / μ with hD
  have D0 : 0 < D := by positivity
  have pos : ∀ x, 0 ≤ x → 0 < Z x := fun x hx => β0.trans_le (hZ x hx)
  have h := OffTheEdge.stays (f := fun x => l x - r / (4 * μ) * (Z x / μ - D * Real.log (Z x))) (m := l 0 - r / (4 * μ) * (Z 0 / μ - D * Real.log (Z 0))) (fun x hx => (dl x hx).sub ((((dZ x hx).div_const μ).sub (((dZ x hx).log (pos x hx).ne').const_mul D)).const_mul (r / (4 * μ)))) le_rfl (fun x hx _ => by
    have zx := (pos x hx).ne'
    have e : r * (Real.exp (l x) * E x) - r / (4 * μ) * (4 * μ * Real.exp (l x) * Z x / μ - D * (4 * μ * Real.exp (l x) * Z x / Z x)) = r * Real.exp (l x) * (E x - (Z x / μ - D)) := by field_simp
    rw [e]
    have := hE x hx
    rw [sub_div] at this
    exact mul_nonneg (mul_nonneg r0 (Real.exp_pos _).le) (by rw [hD]; linarith)) t0
  simp only [Z0] at h
  have zt := pos t t0
  have g := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos (show 0 < Z t / (μ * D) by positivity)) D0.le
  rw [Real.log_div zt.ne' (by positivity), Real.log_mul μ0.ne' D0.ne'] at g
  have g' : D * (Z t / (μ * D) - 1) = Z t / μ - D := by field_simp
  rw [g'] at g
  have e1 : 1 + d * μ / β = μ * D / β := by rw [hD]; field_simp; ring
  have e2 : Real.log (1 + d * μ / β) = Real.log μ + Real.log D - Real.log β := by rw [e1, Real.log_div (by positivity) β0.ne', Real.log_mul μ0.ne' D0.ne']
  rw [e2]
  have k0 : 0 ≤ r / (4 * μ) := by positivity
  have := mul_le_mul_of_nonneg_left (show D * (Real.log μ + Real.log D - Real.log β) - d ≥ β / μ - D * Real.log β - (Z t / μ - D * Real.log (Z t)) by linarith) k0
  linarith

variable {S T J : Type*} [Fintype S] [Fintype T] [Fintype J] {a b r : ℝ} {G : Matrix S T ℝ} {l : ℝ → ℝ} {w : J → ℝ → T → ℝ}

theorem worth_deriv {x : ℝ → T → ℝ} {f : T → ℝ} {t : ℝ} (d : ∀ i, HasDerivAt (fun s => x s i) (f i) t) : HasDerivAt (fun s => worth a b G (x s)) (2 * (f ⬝ᵥ pull a b G (x t))) t := by
  have dG : ∀ i, HasDerivAt (fun s => (G *ᵥ x s) i) ((G *ᵥ f) i) t := fun i => dot_deriv (G i) d
  have h := ((square_deriv (w := fun s => G *ᵥ x s) dG).const_mul b).sub ((square_deriv d).const_mul a)
  convert h using 1
  · rfl
  · rw [pull_dot, dotProduct_comm (G *ᵥ f), dotProduct_comm f]; ring

/-- **From wholly fresh draws a way that pays takes hold, and what is shown falls no further than this first.** Draw `j` may be leant on at the turns `free j`; its part elsewhere is held as it is. -/
theorem takes_hold [DecidableEq T] (r0 : 0 ≤ r) {free : J → Finset T}
    (dl : ∀ t, 0 ≤ t → HasDerivAt l (r * (Real.exp (l t) * ∑ j, worth a b G (w j t))) t)
    (dw : ∀ j t, 0 ≤ t → ∀ i, HasDerivAt (fun s => w j s i) (if i ∈ free j then 2 * Real.exp (l t) * pull a b G (w j t) i else 0) t)
    (k : J) {q : T → ℝ} {μ : ℝ} (μ0 : 0 < μ) (one : q ⬝ᵥ q = 1) (only : ∀ i ∉ free k, q i = 0) (way : ∀ i ∈ free k, pull a b G q i = μ * q i)
    {d : ℝ} (d0 : 0 ≤ d) (E0 : -d ≤ ∑ j, worth a b G (w j 0)) (told : q ⬝ᵥ pull a b G (w k 0) ≠ 0) {t : ℝ} (t0 : 0 ≤ t) :
    let β := (q ⬝ᵥ pull a b G (w k 0)) ^ 2
    l 0 - r / (4 * μ) * ((d + β / μ) * Real.log (1 + d * μ / β) - d) ≤ l t ∧ -d + ((q ⬝ᵥ pull a b G (w k t)) ^ 2 - β) / μ ≤ ∑ j, worth a b G (w j t) ∧ β ≤ (q ⬝ᵥ pull a b G (w k t)) ^ 2 := by
  intro β
  have flip : ∀ x : T → ℝ, q ⬝ᵥ pull a b G x = pull a b G q ⬝ᵥ x := fun x => by
    rw [dotProduct_comm (pull a b G q), pull_dot, pull_dot, dotProduct_comm (G *ᵥ q), dotProduct_comm q]
  refine floor (E := fun s => ∑ j, worth a b G (w j s)) (Z := fun s => (q ⬝ᵥ pull a b G (w k s)) ^ 2) r0 μ0 d0 (by positivity) dl (fun x hx => HasDerivAt.fun_sum fun j _ => worth_deriv (dw j x hx)) (fun x hx => ?_) (fun x hx => ?_) E0 rfl t0
  · have u0 := Real.exp_pos (l x)
    have each : ∀ j, 2 * ((fun i => if i ∈ free j then 2 * Real.exp (l x) * pull a b G (w j x) i else 0) ⬝ᵥ pull a b G (w j x)) = 4 * Real.exp (l x) * ∑ i ∈ free j, pull a b G (w j x) i ^ 2 := fun j => by
      simp only [dotProduct, ite_mul, zero_mul, sum_ite_mem, univ_inter]
      rw [mul_sum, mul_sum]
      exact sum_congr rfl fun i _ => by ring
    simp only [each]
    refine le_trans ?_ (single_le_sum (f := fun j => 4 * Real.exp (l x) * ∑ i ∈ free j, pull a b G (w j x) i ^ 2) (fun j _ => mul_nonneg (by positivity) (sum_nonneg fun i _ => sq_nonneg _)) (mem_univ k))
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have restrict : ∀ f : T → ℝ, q ⬝ᵥ f = ∑ i ∈ free k, q i * f i := fun f => (sum_subset (subset_univ _) fun i _ h => by rw [only i h, zero_mul]).symm
    have cs := sum_mul_sq_le_sq_mul_sq (free k) q (pull a b G (w k x))
    have n : ∑ i ∈ free k, q i ^ 2 = 1 := by rw [← one, restrict]; exact sum_congr rfl fun i _ => sq _
    rwa [n, one_mul, ← restrict] at cs
  · have e : pull a b G q ⬝ᵥ (fun i => if i ∈ free k then 2 * Real.exp (l x) * pull a b G (w k x) i else 0) = 2 * μ * Real.exp (l x) * (q ⬝ᵥ pull a b G (w k x)) := by
      simp only [dotProduct, mul_ite, mul_zero, sum_ite_mem, univ_inter]
      rw [← sum_subset (subset_univ (free k)) fun i _ h => by rw [only i h, zero_mul], mul_sum]
      exact sum_congr rfl fun i hi => by rw [way i hi]; ring
    have h := dot_deriv (pull a b G q) (dw k x hx)
    rw [e] at h
    have h' : HasDerivAt (fun s => q ⬝ᵥ pull a b G (w k s)) (2 * μ * Real.exp (l x) * (q ⬝ᵥ pull a b G (w k x))) x := by simpa only [flip] using h
    convert h'.pow 2 using 1
    norm_num; ring

end FromFresh
end Bamdp
#print axioms Bamdp.FromFresh.floor
#print axioms Bamdp.FromFresh.takes_hold
