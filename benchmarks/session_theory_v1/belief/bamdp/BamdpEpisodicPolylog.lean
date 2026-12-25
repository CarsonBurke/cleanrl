import BamdpRefreeze

/-!
# A bonus in standard deviations of the value: `√N` in every world, a power of `log N` for a fixed prior

The rules of `BamdpFrozen`, `BamdpValue` and `BamdpRefreeze` add a multiple of the variance of a prediction to the pay. For `N` episodes that multiple is
of order `√N`, and for one fixed prior such a bonus can lose a multiple of `√N` to the Bayes optimum (`BamdpFixedPrior`, one step per episode). Here
the critic's target at a state and action is

  mean of `F` + `√(exp x - 1)` × standard deviation of `F`,  with `F = pay + V(next)` and `x = β φᵀPφ / v`,

mean and standard deviation over the outcomes the frozen memory predicts (`aim`), then clipped to a known bound on what the rest of the episode can pay
(`Rounds.cap`). For small `x` the multiple is about `√x`. For large `x`, as at the start, it is huge and the clip decides. `q β` has to be `2 log N + 2 log (1 / c')`
plus, for the first two bounds, the distance of the prior from the world and `J`, the information to be had, of order `d log N`; for the mean over the prior
`θ q β` with some `θ < 1`, and `d log (1 / (1 - θ))` in place of these two. `q = c' = 1` when an outcome is one number (`single`); for more numbers `q < 1` and
`log (1 / c')` grows with how many there are (`exists_fan`). The memory is frozen, and frozen again as in
`BamdpRefreeze`, at the start of each episode and whenever `log det P` has fallen by `r ≥ ℓ`.

* `rate_every`: in every world whose distance from the prior `β` allows for, the loss against full knowledge is at most
  `C (7.3 √(slack ℓ β N J) + 2 J / ℓ + 1)`. `C` is the most an episode can pay.
* `rate_gap`: if besides every action, at every step and state the schedule `Rounds.on` allows, is best or falls short by at least `Δ` (`Gap`), the same rule loses at
  most `C (1 + 7 J / (3 ℓ)) + a / Δ`, `a = 136/3 slack ℓ β C² J`. With finitely many such states every world has such a `Δ` (`exists_gap`).
* `rate_prior`: if gaps below `ε` have prior chance at most `K ε`, the mean loss over the prior is at most `C (1 + 7 J / (3 ℓ)) + K a (1 + log (1 + N C / (K a)))`.
  For fixed `d`, `K`, `C`, `H` that is of order `log³ N`: `β`, `J` and the mean of `1 / Δ` give one logarithm each.
* `rate_bayes`: so no policy, the Bayes optimum included, earns more than that above it in the mean, if the critic is exact.
* `exact_aim`: a critic without errors exists. `Push.both`: a world where every hypothesis holds, one rule, and the bounds of `rate_every` and `rate_prior` in numbers.
The first three bound the loss up to the critic's errors where the agent goes (`lapse`, `4/3 lapse` for the second and third).

Why. For a memory that is off by `x` in the right norm, the world's outcomes and the predicted ones are two Gaussians at chi-squared distance `exp x - 1`,
so no value of the next step moves by more than the bonus (`near`). Hence claims are optimistic, but for episodes that start from a memory too far off, and
there is at most one of those in the mean over all `N` (`crowd_mean`, `crowd_world`, `few`). For the loss, a step's bonus is paid out of the spread of the
claim itself. The claim is bent, `V + η (V - C / 2)²`, so that its mean over the next step gains `η` times the variance; the bonus, at most
`√(x · variance)` up to constants, costs no more than that plus a multiple of `x / η` (`step_cost`), and the bends telescope along the episode (`due_step`).
So no factor `H` is lost by adding up standard deviations step by step. What is left is of order `C² η` per episode and `β J / η` in all. In general
`η` is set by `N`. Where there is a gap, take `η` about `Δ / C²`: as long as an episode's actions are best the claim is not needed, and from the first one
that is not, the rest of the episode loses at least `Δ` in the mean, which pays for the bend (`seek_le`). `cake` takes the mean over the prior.

What this does not say. The constants are far larger than what does well when measured. In `Push` the bound of `rate_prior`, a mean, is
below that of `rate_every`, for each world, only from about `N = 10^9`, and `Push` is one decision per episode with a delayed pay, so it shows that the hypotheses hold together, not what refreezing is worth. That
`log³ N` is needed is not shown; the Bayes optimum itself may do better. With infinitely many states, gaps are as a rule arbitrarily small somewhere
and `Gap` fails: then only `rate_every` remains. Whether a `K` exists has to be checked for each family of worlds. It does not
if gaps vanish to second order across a surface of weights, or if both chances of two actions saturate and the prior is wide. The prior in `rate_prior` is the Gaussian the memory starts from. A bonus with `log (1 + steps left × width)` in place of `β` did
better when measured and is not covered. Planning anew at each step, `r = 0`, is not covered.

Borrowed: standard deviation of the next value as bonus and the telescoping of its variance (Azar, Osband, Munos 2017, and variance-weighted rules for linear
mixtures since); a Gaussian change of mean paid by chi-squared distance and a second moment (Kakade et al. 2020, LC3); logarithmic loss from the smallest gap
of an action (Simchowitz and Jamieson 2019, who clip surpluses; He, Zhou and Gu 2021 for linear mixtures); `log² N` for the mean over a prior with a bounded density near a
tie, one decision per episode (Lai 1987). Rules and rates of this kind are known; what is done here is to prove them for this memory, frozen and refrozen, with all bounds on one rule.

Assumed: as in `BamdpFrozen` and `BamdpRefreeze`: a linear Gaussian world with known features, noise variance, pay and transition map; pay not negative; episodes of `H` steps
from one state that pay at most `C`; `N` known, since `β` depends on it; finitely many actions.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Clip

open Bamdp.Gaussian Bamdp.Frozen Bamdp.Refreeze
open Bamdp.Value hiding strew strew_next strew_meas strew_mean strew_le tally

/-! ### 1. One bounded value seen from two worlds -/

section Near

variable {Y : Type*} [MeasurableSpace Y]

/-- How far the outcome of `f` spreads under `P`. -/
noncomputable def vari (P : Measure Y) (f : Y → ℝ) : ℝ := ∫ y, (f y - ∫ y', f y' ∂P) ^ 2 ∂P

/-- `T` is within a chi-squared distance `exp x - 1` of `P`: no value moves by more than the root of that distance times its own spread. -/
def Near (P T : Measure Y) (x : ℝ) : Prop :=
  ∀ f : Y → ℝ, Measurable f → ∀ B, (∀ y, |f y| ≤ B) → ∀ c,
    |∫ y, f y ∂T - ∫ y, f y ∂P| ≤ √((∫ y, (f y - c) ^ 2 ∂P) * (Real.exp x - 1))

variable {P T : Measure Y} [IsProbabilityMeasure P] [IsProbabilityMeasure T] {x : ℝ}

lemma Near.mono {x' : ℝ} (h : Near P T x) (hx : x ≤ x') : Near P T x' := fun f hf B hB c =>
  (h f hf B hB c).trans (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (sub_le_sub_right (Real.exp_le_exp.2 hx) _) (integral_nonneg fun _ => sq_nonneg _)))

lemma vari_nonneg (P : Measure Y) (f : Y → ℝ) : 0 ≤ vari P f := integral_nonneg fun _ => sq_nonneg _

/-- What a bound with a free slope says at the best slope. -/
lemma best_slope {X a e : ℝ} (ha : 0 ≤ a) (he : 0 ≤ e) (h : ∀ t : ℝ, 0 < t → X ≤ t / 2 * a + e / (2 * t)) : X ≤ √(a * e) := by
  rcases le_or_gt X 0 with h0 | h0
  · exact h0.trans (Real.sqrt_nonneg _)
  refine Real.le_sqrt_of_sq_le ?_
  have k : ∀ t : ℝ, 0 < t → 2 * t * X ≤ t ^ 2 * a + e := fun t ht => by
    have := mul_le_mul_of_nonneg_left (h t ht) (by positivity : 0 ≤ 2 * t)
    have e1 : 2 * t * (t / 2 * a + e / (2 * t)) = t ^ 2 * a + e := by field_simp
    linarith
  rcases ha.eq_or_lt with rfl | a0
  · have := k ((e + 1) / X) (by positivity)
    have e1 : 2 * ((e + 1) / X) * X = 2 * (e + 1) := by field_simp
    rw [e1] at this; nlinarith
  · have := k (X / a) (by positivity)
    have e1 : 2 * (X / a) * X = 2 * (X ^ 2 / a) := by ring
    have e2 : (X / a) ^ 2 * a = X ^ 2 / a := by field_simp
    rw [e1, e2] at this
    have : X ^ 2 / a ≤ e := by linarith
    rw [div_le_iff₀ a0] at this; linarith

lemma sq_dev_int {μ : Measure Y} [IsFiniteMeasure μ] {f : Y → ℝ} (hf : Measurable f) {B : ℝ} (hB : ∀ y, |f y| ≤ B) (c : ℝ) :
    Integrable (fun y => (f y - c) ^ 2) μ :=
  bdd_int ((hf.sub_const c).pow_const 2) (B := (B + |c|) ^ 2) fun y => by
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (add_le_add_left (hB y) _)) 2

lemma exp_two {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : Real.exp x ≤ 1 + 2 * x := by
  have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ (1 : ℝ)) (sub_nonneg.2 h1) h0 (by ring)
  simp only [smul_eq_mul, Real.exp_zero, mul_zero, zero_add, mul_one] at hc
  have h2 := exp_le_cubic (x := 1 / 2) (by rw [abs_of_pos] <;> norm_num)
  have h3 : Real.exp 1 = Real.exp (1 / 2) * Real.exp (1 / 2) := by rw [← Real.exp_add]; norm_num
  have h4 : Real.exp 1 ≤ 3 := by rw [h3]; nlinarith [Real.exp_pos (1 / 2)]
  nlinarith

/-- **One step.** A plan made in `P` with the bonus of `f`, lived in `T`. The bend pays for the spread, so what is left is linear in `x`. -/
lemma step_cost (hN : Near P T x) (hx : 0 ≤ x) {η C : ℝ} (hη : 0 < η) (h : η * C ≤ 1) {f : Y → ℝ} (hf : Measurable f) (h0 : ∀ y, 0 ≤ f y)
    (h1 : ∀ y, f y ≤ C) {R v o : ℝ} (hR : 0 ≤ R) (hv : 0 ≤ v) (hRv : R + v ≤ C) (hRf : ∀ y, R + f y ≤ C) (ho : 0 ≤ o)
    (hvf : v ≤ ∫ y, f y ∂P + √(vari P f * (Real.exp x - 1)) + o) :
    bent η C (R + v) ≤ ∫ y, bent η C (R + f y) ∂T + 17 * x / η + 2 * o := by
  have ab : ∀ y, |f y| ≤ C := fun y => by rw [abs_of_nonneg (h0 y)]; exact h1 y
  have C0 : 0 ≤ C := (add_nonneg hR hv).trans hRv
  have iT : Integrable f T := bdd_int hf ab
  have iP : Integrable f P := bdd_int hf ab
  have b0 : 0 ≤ ∫ y, bent η C (R + f y) ∂T := integral_nonneg fun y => (add_nonneg hR (h0 y)).trans (le_bent hη.le _)
  rcases le_or_gt x 1 with hx1 | hx1
  swap
  · have e1 := bent_le (C := C) hη.le (add_nonneg hR hv) hRv
    have e2 : η * C ^ 2 ≤ C := by nlinarith
    have e3 : C ≤ x / η := by rw [le_div_iff₀ hη]; linarith
    have e4 : 17 * x / η = 17 * (x / η) := by ring
    rw [e4]; linarith
  set E := Real.exp x - 1 with hE
  have E0 : 0 ≤ E := by linarith [Real.one_le_exp hx]
  have E1 : E ≤ 2 * x := by linarith [exp_two hx hx1]
  set w := ∫ y, f y ∂T with hw
  set V := ∫ y, (f y - w) ^ 2 ∂T with hV
  have V0 : 0 ≤ V := integral_nonneg fun _ => sq_nonneg _
  have i2 : Integrable (fun y => (f y - w) ^ 2) T := sq_dev_int hf ab w
  have i2P : Integrable (fun y => (f y - w) ^ 2) P := sq_dev_int hf ab w
  obtain ⟨w0, w1⟩ := mean_mem' (μ := T) hf h0 h1
  -- the spread in `P`, taken around the mean in `T`
  set U := ∫ y, (f y - w) ^ 2 ∂P with hU
  have U0 : 0 ≤ U := integral_nonneg fun _ => sq_nonneg _
  have d1 : ∀ y, |f y - w| ≤ C := fun y => abs_le.2 ⟨by linarith [h0 y], by linarith [h1 y]⟩
  have d2 : ∀ y, (f y - w) ^ 2 ≤ C ^ 2 := fun y => by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (d1 y) 2
  have UV : U ≤ 2 * V + C ^ 2 * E := by
    have k := hN (fun y => (f y - w) ^ 2) ((hf.sub_const w).pow_const 2) (C ^ 2) (fun y => by rw [abs_of_nonneg (sq_nonneg _)]; exact d2 y) 0
    have k1 : ∫ y, ((f y - w) ^ 2 - 0) ^ 2 ∂P ≤ C ^ 2 * U := by
      rw [hU, ← integral_const_mul]
      refine integral_mono (sq_dev_int ((hf.sub_const w).pow_const 2) (B := C ^ 2) (fun y => by rw [abs_of_nonneg (sq_nonneg _)]; exact d2 y) 0)
        (i2P.const_mul _) fun y => ?_
      have := mul_le_mul_of_nonneg_right (d2 y) (sq_nonneg (f y - w))
      dsimp only; linarith
    have k2 : √((∫ y, ((f y - w) ^ 2 - 0) ^ 2 ∂P) * E) ≤ (U + C ^ 2 * E) / 2 := by
      refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
      have := mul_le_mul_of_nonneg_right k1 E0
      nlinarith [sq_nonneg (U - C ^ 2 * E)]
    have k3 := (abs_le.1 (k.trans k2)).1
    linarith
  have vU : vari P f ≤ U := by
    have e : U = vari P f + (∫ y, f y ∂P - w) ^ 2 := by
      set p := ∫ y, f y ∂P with hp
      have : ∀ y, (f y - w) ^ 2 = (f y - p) ^ 2 + (2 * (p - w) * (f y - p) + (p - w) ^ 2) := fun y => by ring
      rw [hU]; simp only [this]
      have j1 : Integrable (fun y => 2 * (p - w) * (f y - p)) P := (iP.sub (integrable_const p)).const_mul _
      have j2 : Integrable (fun y => 2 * (p - w) * (f y - p) + (p - w) ^ 2) P := j1.add (integrable_const _)
      rw [integral_add (sq_dev_int hf ab p) j2, integral_add j1 (integrable_const _), integral_const_mul,
        integral_sub iP (integrable_const _)]
      simp [← hp, vari]
    rw [e]; exact le_add_of_nonneg_right (sq_nonneg _)
  have r1 : √(U * E) ≤ η * V / 4 + 17 / 8 * E / η := by
    refine Real.sqrt_le_iff.2 ⟨by positivity, ?_⟩
    have s1 : U * E ≤ (2 * V + C ^ 2 * E) * E := mul_le_mul_of_nonneg_right UV E0
    have s2 : C ^ 2 * E * E ≤ (E / η) ^ 2 := by
      have : C ≤ 1 / η := by rw [le_div_iff₀ hη]; linarith
      have := pow_le_pow_left₀ C0 this 2
      calc C ^ 2 * E * E = C ^ 2 * E ^ 2 := by ring
        _ ≤ (1 / η) ^ 2 * E ^ 2 := mul_le_mul_of_nonneg_right this (sq_nonneg _)
        _ = _ := by ring
    set e := E / η with he
    have e0 : 0 ≤ e := div_nonneg E0 hη.le
    have eE : E = e * η := by rw [he]; field_simp
    have s3 : V * E = V * η * e := by rw [eE]; ring
    have s4 : 17 / 8 * E / η = 17 / 8 * e := by rw [he]; ring
    rw [s4]
    nlinarith [mul_nonneg V0 hη.le, sq_nonneg (η * V / 4 - 15 / 8 * e), sq_nonneg e]
  have r2 : √(vari P f * E) ≤ √(U * E) := Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_right vU E0)
  have r3 := (abs_le.1 (hN f hf C ab w)).1
  have r4 : v ≤ w + (η * V / 2 + 17 / 4 * E / η + o) := by
    have : 17 / 4 * E / η = 2 * (17 / 8 * E / η) := by ring
    rw [this]; linarith
  have r5 := bent_mono hη.le h (add_nonneg hR hv) hRv (add_nonneg hR w0) (y := R + w)
    (by simpa using integral_mono ((integrable_const R).add iT) (integrable_const C) hRf |>.trans_eq' (by rw [integral_add' (integrable_const R) iT]; simp [hw]))
    (d := η * V / 2 + 17 / 4 * E / η + o) (by positivity) (by linarith)
  have e2 : ∫ y, bent η C (R + f y) ∂T = bent η C (R + w) + η * V := by
    have : ∀ y, bent η C (R + f y) = bent η C (R + w) + ((1 + 2 * η * (R + w - C / 2)) * (f y - w) + η * (f y - w) ^ 2) := fun y => by unfold bent; ring
    simp only [this]
    have j1 : Integrable (fun y => (1 + 2 * η * (R + w - C / 2)) * (f y - w)) T := (iT.sub (integrable_const w)).const_mul _
    have j2 : Integrable (fun y => η * (f y - w) ^ 2) T := i2.const_mul η
    have j3 : Integrable (fun y => (1 + 2 * η * (R + w - C / 2)) * (f y - w) + η * (f y - w) ^ 2) T := j1.add j2
    rw [integral_add (integrable_const _) j3, integral_add j1 j2, integral_const_mul, integral_const_mul,
      integral_sub iT (integrable_const _)]
    simp [← hw, ← hV]
  have r6 : 17 / 4 * E / η ≤ 17 / 2 * x / η := by
    rw [div_le_div_iff_of_pos_right hη]; linarith
  have r7 : 17 * x / η = 2 * (17 / 2 * x / η) := by ring
  rw [e2, r7]; linarith

end Near

/-! ### 2. Two Gaussian worlds -/

section Gauss

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]

/-- The square of a Gaussian density over another one is a Gaussian density again, times `exp` of twice the relative entropy. -/
lemma lik_sq {v : ℝ} (hv : 0 < v) (φ : k → ℝ) (W' W : m → k → ℝ) (y : m → ℝ) :
    Belief.lik v φ W y ^ 2 = Real.exp (2 * swapCost v φ W' W) * Belief.lik v φ (fun j => (2 : ℝ) • W j - W' j) y * Belief.lik v φ W' y := by
  unfold Belief.lik swapCost
  rw [mul_assoc, ← Finset.prod_mul_distrib, ← Finset.prod_pow, Finset.mul_sum, Finset.mul_sum, Real.exp_sum, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  unfold Belief.normal
  have e : φ ⬝ᵥ ((2 : ℝ) • W j - W' j) = 2 * (φ ⬝ᵥ W j) - φ ⬝ᵥ W' j := by rw [dotProduct_sub, dotProduct_smul, smul_eq_mul]
  have e' : φ ⬝ᵥ (W j - W' j) = φ ⬝ᵥ W j - φ ⬝ᵥ W' j := dotProduct_sub _ _ _
  rw [e, e']
  set a := φ ⬝ᵥ W j; set b := φ ⬝ᵥ W' j; set n := (√(2 * Real.pi * v))⁻¹
  have : (n * Real.exp (-(v⁻¹ * (y j - a) ^ 2) / 2)) ^ 2 = n * n * (Real.exp (-(v⁻¹ * (y j - a) ^ 2) / 2) * Real.exp (-(v⁻¹ * (y j - a) ^ 2) / 2)) := by ring
  rw [this, ← Real.exp_add]
  have : Real.exp (2 * ((2 * v)⁻¹ * (a - b) ^ 2)) * (n * Real.exp (-(v⁻¹ * (y j - (2 * a - b)) ^ 2) / 2) * (n * Real.exp (-(v⁻¹ * (y j - b) ^ 2) / 2)))
      = n * n * (Real.exp (2 * ((2 * v)⁻¹ * (a - b) ^ 2)) * Real.exp (-(v⁻¹ * (y j - (2 * a - b)) ^ 2) / 2) * Real.exp (-(v⁻¹ * (y j - b) ^ 2) / 2)) := by ring
  rw [this, ← Real.exp_add, ← Real.exp_add]
  congr 2; field_simp; ring

variable {S A : Type*} [MeasurableSpace S] [MeasurableSpace A] (G : Setup S A k m)

lemma lik_int (W : m → k → ℝ) (s : S) (a : A) : Integrable (Belief.lik G.v (G.φ s a) W) ∧ ∫ y, Belief.lik G.v (G.φ s a) W y = 1 :=
  Belief.lik_integral G.v_pos _

/-- **How far a Gaussian world is from another**, for any bounded value: the root of its spread, times the root of `exp (d²) - 1`, with `d` the
distance of the means in units of the noise. -/
lemma near (W' W : m → k → ℝ) (s : S) (a : A) :
    Near (world G W' (s, a)) (world G W (s, a)) (2 * swapCost G.v (G.φ s a) W' W) := by
  intro f hf B hB c
  have hv := G.v_pos
  set E := Real.exp (2 * swapCost G.v (G.φ s a) W' W) with hE
  set p := Belief.lik G.v (G.φ s a) W' with hp
  set q := Belief.lik G.v (G.φ s a) W with hq
  set r := Belief.lik G.v (G.φ s a) (fun j => (2 : ℝ) • W j - W' j) with hr
  obtain ⟨ip, ep⟩ := lik_int G W' s a
  obtain ⟨iq, eq⟩ := lik_int G W s a
  obtain ⟨ir, er⟩ := lik_int G (fun j => (2 : ℝ) • W j - W' j) s a
  have p0 : ∀ y, 0 ≤ p y := lik_nonneg' _ _ _
  have q0 : ∀ y, 0 ≤ q y := lik_nonneg' _ _ _
  have r0 : ∀ y, 0 ≤ r y := lik_nonneg' _ _ _
  have E1 : 1 ≤ E := Real.one_le_exp (mul_nonneg two_pos.le (by
    unfold swapCost; exact mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)))
  have pq : ∀ y, q y ^ 2 = E * r y * p y := lik_sq hv _ W' W
  have mfc : Measurable fun y => f y - c := hf.sub_const c
  have bfc : ∀ y, ‖f y - c‖ ≤ B + |c| := fun y => (abs_sub _ _).trans (add_le_add_left (hB y) _)
  have b2 : ∀ y, ‖(f y - c) ^ 2‖ ≤ (B + |c|) ^ 2 := fun y => by
    rw [norm_pow]; exact pow_le_pow_left₀ (norm_nonneg _) (bfc y) 2
  have jq : Integrable (fun y => (f y - c) * q y) := iq.bdd_mul mfc.aestronglyMeasurable (Filter.Eventually.of_forall bfc)
  have jp : Integrable (fun y => (f y - c) * p y) := ip.bdd_mul mfc.aestronglyMeasurable (Filter.Eventually.of_forall bfc)
  have j2 : Integrable (fun y => (f y - c) ^ 2 * p y) := ip.bdd_mul (mfc.pow_const 2).aestronglyMeasurable (Filter.Eventually.of_forall b2)
  have shift : ∀ {l : (m → ℝ) → ℝ}, Integrable l → ∫ y, l y = 1 → ∫ y, f y * l y = (∫ y, (f y - c) * l y) + c := fun {l} il el => by
    have h1 : Integrable (fun y => (f y - c) * l y) := il.bdd_mul mfc.aestronglyMeasurable (Filter.Eventually.of_forall bfc)
    have : ∀ y, f y * l y = (f y - c) * l y + c * l y := fun y => by ring
    simp only [this]
    rw [integral_add h1 (il.const_mul c), integral_const_mul, el, mul_one]
  rw [world_integral, world_integral, world_integral, shift iq eq, shift ip ep, add_sub_add_right_eq_sub, ← integral_sub jq jp]
  have a0 : 0 ≤ ∫ y, (f y - c) ^ 2 * p y := integral_nonneg fun y => mul_nonneg (sq_nonneg _) (p0 y)
  -- both signs, for every slope
  have key : ∀ σ : ℝ, σ ^ 2 = 1 → ∀ t : ℝ, 0 < t →
      σ * ∫ y, ((f y - c) * q y - (f y - c) * p y) ≤ t / 2 * (∫ y, (f y - c) ^ 2 * p y) + (E - 1) / (2 * t) := fun σ hσ t ht => by
    have rhs : t / 2 * (∫ y, (f y - c) ^ 2 * p y) + (E - 1) / (2 * t)
        = ∫ y, (t / 2 * ((f y - c) ^ 2 * p y) + (2 * t)⁻¹ * (E * r y - 2 * q y + p y)) := by
      have i3 : Integrable (fun y => (2 * t)⁻¹ * (E * r y - 2 * q y + p y)) := (((ir.const_mul E).sub (iq.const_mul 2)).add ip).const_mul _
      have ip' : Integrable p := ip
      have iq' : Integrable q := iq
      have ir' : Integrable r := ir
      have ep' : ∫ y, p y = 1 := ep
      have eq' : ∫ y, q y = 1 := eq
      have er' : ∫ y, r y = 1 := er
      have i4 : Integrable (fun y => E * r y - 2 * q y) := (ir'.const_mul E).sub (iq'.const_mul 2)
      have I : ∫ y, (E * r y - 2 * q y + p y) = E - 1 := by
        rw [integral_add i4 ip', integral_sub (ir'.const_mul E) (iq'.const_mul 2), integral_const_mul, integral_const_mul, er', eq', ep']; ring
      rw [integral_add (j2.const_mul _) i3, integral_const_mul, integral_const_mul, I]
      ring
    rw [rhs, ← integral_const_mul]
    refine integral_mono ((jq.sub jp).const_mul σ) ((j2.const_mul _).add ((((ir.const_mul E).sub (iq.const_mul 2)).add ip).const_mul _)) fun y => ?_
    -- pointwise: `u (q - p) ≤ t/2 u² p + (q - p)² / (2 t p)`
    dsimp only
    set u := f y - c
    rcases (p0 y).eq_or_lt with h0 | h0
    · have q00 : q y = 0 := by have := pq y; rw [← h0, mul_zero] at this; exact pow_eq_zero_iff two_ne_zero |>.1 this
      rw [q00, ← h0]
      have : 0 ≤ (2 * t)⁻¹ * (E * r y) := mul_nonneg (by positivity) (mul_nonneg (zero_le_one.trans E1) (r0 y))
      simpa using this
    · have e1 : E * r y - 2 * q y + p y = (q y - p y) ^ 2 / p y := by
        rw [eq_div_iff h0.ne']; linear_combination -(pq y)
      rw [e1]
      have e2 : t / 2 * (u ^ 2 * p y) + (2 * t)⁻¹ * ((q y - p y) ^ 2 / p y) - σ * (u * q y - u * p y)
          = (2 * t * p y)⁻¹ * (t * u * p y - σ * (q y - p y)) ^ 2 := by
        field_simp; linear_combination (-(q y - p y) ^ 2) * hσ
      have : 0 ≤ (2 * t * p y)⁻¹ * (t * u * p y - σ * (q y - p y)) ^ 2 := by positivity
      linarith
  refine abs_le'.2 ⟨?_, ?_⟩
  · have := best_slope a0 (sub_nonneg.2 E1) fun t ht => key 1 (by norm_num) t ht
    rwa [one_mul] at this
  · have := best_slope a0 (sub_nonneg.2 E1) fun t ht => key (-1) (by norm_num) t ht
    rwa [neg_one_mul] at this

end Gauss

/-! ### 3. The rule, and the life of its agent -/

section Rule

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

variable (τ M) in
/-- **The target of the critic.** Pay and next value `F`, averaged over the outcomes the frozen memory predicts, plus a bonus: the standard deviation
of `F` over the same outcomes, times `√(exp x - 1)`, which is about `√x`. `x` is the squared error to allow for, in units of the noise. -/
noncomputable def aim (x : Z → S → A → ℝ) (V : Z → ℕ → S → ℝ) (z : Z) (h : ℕ) (s : S) (a : A) : ℝ :=
  ∫ y, (τ.pay s a y + V z h (τ.move s a y)) ∂(M.guess (z, (s, a)))
    + √(vari (M.guess (z, (s, a))) (fun y => τ.pay s a y + V z h (τ.move s a y)) * (Real.exp (x z s a) - 1))

/-- The critic falls short of no action's target by more than `under z`. -/
def Raises (x : Z → S → A → ℝ) (c : Claims τ M E) : Prop :=
  ∀ z {h s} a, E.on (h + 1) s → min (E.cap (h + 1) s) (aim τ M x c.V z h s a) ≤ c.V z (h + 1) s + c.under z

/-- How much the critic claims beyond its target at the action the actor takes. -/
noncomputable def exceed (x : Z → S → A → ℝ) (c : Claims τ M E) (z : Z) (h : ℕ) (s : S) : ℝ :=
  max 0 (c.V z (h + 1) s - aim τ M x c.V z h s (c.act z h s))

variable {x : Z → S → A → ℝ} {c : Claims τ M E}

lemma aim_nonneg (z : Z) (h : ℕ) (s : S) (a : A) : 0 ≤ aim τ M x c.V z h s a :=
  add_nonneg (integral_nonneg fun _ => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)) (Real.sqrt_nonneg _)

lemma exceed_mem (hC : 0 ≤ C) (z : Z) (h : ℕ) (s : S) : 0 ≤ exceed x c z h s ∧ exceed x c z h s ≤ C :=
  ⟨le_max_left _ _, max_le hC (by have := aim_nonneg (x := x) (c := c) z h s (c.act z h s); have := c.V_le z (h + 1) s; linarith)⟩

lemma aim_meas (hx : Measurable fun p : Z × (S × A) => x p.1 p.2.1 p.2.2) (V : Z → ℕ → S → ℝ) (hV : ∀ h, Measurable fun p : Z × S => V p.1 h p.2) (h : ℕ) :
    Measurable fun p : Z × (S × A) => aim τ M x V p.1 h p.2.1 p.2.2 := by
  have m : Measurable fun q : (Z × (S × A)) × Y => τ.pay q.1.2.1 q.1.2.2 q.2 + V q.1.1 h (τ.move q.1.2.1 q.1.2.2 q.2) :=
    (τ.pay_meas.comp (measurable_fst.snd.prodMk measurable_snd)).add ((hV h).comp (measurable_fst.fst.prodMk
      (τ.move_meas.comp (measurable_fst.snd.prodMk measurable_snd))))
  have m1 := (m.stronglyMeasurable.integral_kernel_prod_right' (κ := M.guess)).measurable
  have m2 := ((m.sub (m1.comp measurable_fst)).pow_const 2).stronglyMeasurable.integral_kernel_prod_right' (κ := M.guess)
  exact m1.add ((m2.measurable.mul (hx.exp.sub_const 1)).sqrt)

lemma exceed_meas (hx : Measurable fun p : Z × (S × A) => x p.1 p.2.1 p.2.2) (h : ℕ) : Measurable fun p : Z × S => exceed x c p.1 h p.2 := by
  have g : Measurable fun p : Z × S => (p.1, (p.2, c.act p.1 h p.2)) := measurable_fst.prodMk (measurable_snd.prodMk (c.act_meas h))
  have t : Measurable fun p : Z × S => aim τ M x c.V p.1 h p.2 (c.act p.1 h p.2) :=
    (aim_meas (τ := τ) (M := M) hx c.V c.V_meas h).comp (f := fun p : Z × S => (p.1, (p.2, c.act p.1 h p.2))) g
  have d : Measurable fun p : Z × S => c.V p.1 (h + 1) p.2 - aim τ M x c.V p.1 h p.2 (c.act p.1 h p.2) := (c.V_meas (h + 1)).sub t
  unfold exceed
  exact Measurable.max measurable_const d

/-- The charge for the critic's errors at a state, on a set `D` twice what it claims too much there. -/
lemma charge_meas (hx : Measurable fun p : Z × (S × A) => x p.1 p.2.1 p.2.2) {D : Set (Full S Z)} [DecidablePred (· ∈ D)] (hD : MeasurableSet D) :
    Measurable fun p : Full S Z => if p ∈ D then 2 * exceed x c p.2.2.1 (p.2.2.2 - 1) p.1 + c.under p.2.2.1 else c.under p.2.2.1 := by
  have h : Measurable fun q : (Z × S) × ℕ => exceed x c q.1.1 q.2 q.1.2 :=
    clocked (f := fun (p : Z × S) h => exceed x c p.1 h p.2) fun h => exceed_meas hx h
  have g : Measurable fun p : Full S Z => ((p.2.2.1, p.1), p.2.2.2 - 1) :=
    (measurable_snd.snd.fst.prodMk measurable_fst).prodMk ((Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp measurable_snd.snd.snd)
  generalize exceed x c = e at h ⊢
  have h1 : Measurable fun p : Full S Z => e p.2.2.1 (p.2.2.2 - 1) p.1 := h.comp g
  have h2 : Measurable fun p : Full S Z => c.under p.2.2.1 := c.under_meas.comp measurable_snd.snd.fst
  exact Measurable.ite hD ((h1.const_mul 2).add h2) h2

variable {T : Kernel (S × A) Y} [IsMarkovKernel T] [Finite A] [Nonempty A]

/-- **Optimism.** Where the world is within the allowed error of the memory, the critic claims at least what the world can pay. -/
lemma claims_best (hr : Raises x c) {z : Z} (hz : ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a)) :
    ∀ h s, E.on h s → Frozen.best τ T h s ≤ c.V z h s + h * c.under z := by
  intro h
  induction h with
  | zero => intro s _; simp [Frozen.best, c.V_zero]
  | succ h ih =>
    intro s hs
    have u0 := c.under_nonneg z
    refine ciSup_le fun a => ?_
    set F : Y → ℝ := fun y => τ.pay s a y + c.V z h (τ.move s a y) with hF
    have mF : Measurable F := (pay_meas' _ _).add ((V_meas' c z h).comp (move_meas' _ _))
    have F0 : ∀ y, 0 ≤ F y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have F1 : ∀ y, F y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs; have h3 := E.cap_le hs
      change τ.pay s a y + c.V z h (τ.move s a y) ≤ C; linarith
    have ab : ∀ y, |F y| ≤ C := fun y => by rw [abs_of_nonneg (F0 y)]; exact F1 y
    have iF : Integrable F (T (s, a)) := bdd_int mF ab
    have k1 : ∫ y, (τ.pay s a y + Frozen.best τ T h (τ.move s a y)) ∂(T (s, a)) ≤ ∫ y, F y ∂(T (s, a)) + h * c.under z := by
      have := integral_mono (best_int h s a) (iF.add (integrable_const (h * c.under z))) fun y => by
        have := ih _ (E.step a y hs)
        simp only [Pi.add_apply, hF]; linarith
      refine this.trans (le_of_eq ?_)
      rw [integral_add' iF (integrable_const _)]; simp
    have k2 := (abs_le.1 (hz s a F mF C ab (∫ y, F y ∂(M.guess (z, (s, a)))))).2
    have k3 : ∫ y, F y ∂(T (s, a)) ≤ aim τ M x c.V z h s a := by
      unfold aim vari; linarith
    have k4 : ∫ y, (τ.pay s a y + Frozen.best τ T h (τ.move s a y)) ∂(T (s, a)) ≤ E.cap (h + 1) s := by
      have m := (best_mem (τ := τ) (T := T) h)
      exact (mean_mem' ((pay_meas' s a).add (m.1.comp (move_meas' s a))) (fun y => add_nonneg (τ.pay_nonneg _ _ _) (m.2 _).1)
        fun y => (add_le_add_right (best_le_cap E h _ (E.step a y hs)) _).trans (E.cap_step a y hs)).2
    have k5 := hr z a hs
    have hu : 0 ≤ (h : ℝ) * c.under z := mul_nonneg (Nat.cast_nonneg _) u0
    push_cast
    rcases min_le_iff.1 k5 with g | g <;> linarith

end Rule

section Life

open scoped Classical

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]
variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C κ κ' ℓ : ℝ} {E : Rounds τ H s0 C} {T : Kernel (S × A) Y}

/-- A running bound on the number of episodes to come that start from a memory in `bad`. -/
structure Count (τ : Task S A Y) (M : Memo S A Y Z) (H : ℕ) (T : Kernel (S × A) Y) (bad : Z → Prop) (f : Full S Z → A) where
  acc : ℕ → Full S Z → ℝ
  nonneg : ∀ n x, 0 ≤ acc n x
  int : ∀ n x, Integrable (fun y => acc n (next τ M H x (f x) y)) (T (x.1, f x))
  step : ∀ n x, (if x.2.2.2 = H ∧ bad x.2.1 then 1 else 0) + ∫ y, acc n (next τ M H x (f x) y) ∂(T (x.1, f x)) ≤ acc (n + 1) x

variable {c : Claims τ M E} {x : Z → S → A → ℝ} {f : Full S Z → A} {L : Ledger M T κ κ' ℓ} {bad : Z → Prop}

/-- A fee that covers `lam` times the critic's errors: what it claims beyond its target where the agent stands, twice, and what it may fall short by.
Once the episode's first memory is spent, only the second. -/
structure Covers (x : Z → S → A → ℝ) (c : Claims τ M E) (L : Ledger M T κ κ' ℓ) (lam b : ℝ) (u : Full S Z → ℝ) : Prop where
  meas : Measurable u
  nonneg : ∀ p, 0 ≤ u p
  le : ∀ p, u p ≤ 3 * b
  under : ∀ p, lam * c.under p.2.2.1 ≤ u p
  err : ∀ p, L.spent p.2.2.1 p.2.1 < ℓ → lam * (2 * exceed x c p.2.2.1 (p.2.2.2 - 1) p.1 + c.under p.2.2.1) ≤ u p

/-- What a life of `n` more steps can still draw on: its pay and fees, write-offs of badly started episodes, and `K` for each unit of information. -/
noncomputable def fund (u : Full S Z → ℝ) (L : Ledger M T κ κ' ℓ) (B : Count τ M H T bad f) (C K : ℝ) (n : ℕ) (p : Full S Z) : ℝ :=
  run τ M H u f T n p + C * B.acc n p + K * L.room n p.2.1

variable [IsMarkovKernel T] (B : Count τ M H T bad f) {u : Full S Z → ℝ} {lam b K : ℝ} (hu : Covers x c L lam b u) (mf : Measurable f)
  (hf : Loyal c f L) (hC : 0 < C) (hb0 : 0 ≤ b) (hK : 0 ≤ K) (hℓ : 0 < ℓ)

include hu mf hb0 in
lemma fund_int (n : ℕ) (p : Full S Z) : Integrable (fun y => fund u L B C K n (next τ M H p (f p) y)) (T (p.1, f p)) := by
  obtain ⟨m, bd⟩ := run_mem (τ := τ) (M := M) (H := H) (C := b) hu.meas (fun p => ⟨hu.nonneg p, hu.le p⟩) mf T hb0 n
  have h : Measurable fun y => run τ M H u f T n (next τ M H p (f p) y) := m.comp (next_meas' p (f p))
  exact ((bdd_int h fun y => by rw [abs_of_nonneg (bd _).1]; exact (bd _).2).add ((B.int n p).const_mul _)).add ((Refreeze.room_int n p).const_mul K)

include hu mf hC hb0 hK in
lemma fund_step (n : ℕ) (p : Full S Z) :
    ∫ y, (τ.pay p.1 (f p) y + fund u L B C K n (next τ M H p (f p) y)) ∂(T (p.1, f p)) + u p
      + C * (if p.2.2.2 = H ∧ bad p.2.1 then 1 else 0) + K * L.gain p.2.1 p.1 (f p) ≤ fund u L B C K (n + 1) p := by
  obtain ⟨m, bd⟩ := run_mem (τ := τ) (M := M) (H := H) (C := b) hu.meas (fun p => ⟨hu.nonneg p, hu.le p⟩) mf T hb0 n
  have h : Measurable fun y => run τ M H u f T n (next τ M H p (f p) y) := m.comp (next_meas' p (f p))
  have ir : Integrable (fun y => run τ M H u f T n (next τ M H p (f p) y)) (T (p.1, f p)) :=
    bdd_int h fun y => by rw [abs_of_nonneg (bd _).1]; exact (bd _).2
  have ip := pay_int (τ := τ) (T := T) p.1 (f p)
  have i1 : Integrable (fun y => τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y)) (T (p.1, f p)) :=
    (ip.add (integrable_const _)).add ir
  have i2 := (B.int n p).const_mul C
  have i3 := (Refreeze.room_int (τ := τ) (H := H) (L := L) (f := f) n p).const_mul K
  have e : ∀ y, τ.pay p.1 (f p) y + fund u L B C K n (next τ M H p (f p) y) =
      (τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y)) + C * B.acc n (next τ M H p (f p) y)
        + K * L.room n (next τ M H p (f p) y).2.1 - u p := fun y => by unfold fund; ring
  simp only [e]
  have i4 : Integrable (fun y => τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y) + C * B.acc n (next τ M H p (f p) y)) (T (p.1, f p)) :=
    i1.add i2
  have i5 : Integrable (fun y => τ.pay p.1 (f p) y + u p + run τ M H u f T n (next τ M H p (f p) y) + C * B.acc n (next τ M H p (f p) y)
      + K * L.room n (next τ M H p (f p) y).2.1) (T (p.1, f p)) := i4.add i3
  rw [integral_sub i5 (integrable_const _), integral_add i4 i3, integral_add i1 i2, integral_const_mul, integral_const_mul]
  have r1 : ∫ y, L.room n (next τ M H p (f p) y).2.1 ∂(T (p.1, f p)) + L.gain p.2.1 p.1 (f p) ≤ L.room (n + 1) p.2.1 := by
    have h0 := integral_mono (Refreeze.room_int (τ := τ) (H := H) (L := L) (f := f) n p) (integrable_const (L.room (n + 1) p.2.1 - L.gain p.2.1 p.1 (f p))) fun y => by
      have := L.room_step n p.2.1 p.1 (f p) y; dsimp only; rw [next_live]; linarith
    simp only [integral_const, probReal_univ, one_smul] at h0; linarith
  have r2 := mul_le_mul_of_nonneg_left r1 hK
  have r3 := mul_le_mul_of_nonneg_left (B.step n p) hC.le
  simp only [integral_const, probReal_univ, one_smul]
  unfold fund; rw [run]; linarith

variable {v : ℝ}

/-- With `q` whole episodes to come, the fund holds at least `q` times `v`. -/
def Funds (H : ℕ) (s0 : S) (u : Full S Z → ℝ) (L : Ledger M T κ κ' ℓ) (B : Count τ M H T bad f) (C K v : ℝ) (q : ℕ) : Prop :=
  ∀ p, Fresh H s0 p → q * v ≤ fund u L B C K (q * H) p

include hu mf hC hb0 hK in
/-- Whatever happens in the rest of an episode, the episodes after it are still paid for. -/
lemma fund_floor {q : ℕ} (hq : Funds H s0 u L B C K v q) : ∀ j p, p.2.2.2 = j + 1 → E.on (j + 1) p.1 →
    q * v + (j + 1 : ℕ) * (lam * c.under p.2.2.1) + C * (if p.2.2.2 = H ∧ bad p.2.1 then 1 else 0)
      + K * L.gain p.2.1 p.1 (f p) ≤ fund u L B C K (q * H + (j + 1)) p := by
  intro j
  induction j with
  | zero =>
    intro p hp hs
    refine le_trans ?_ (fund_step B hu mf hC hb0 hK (q * H) p)
    have h1 : q * v ≤ ∫ y, (τ.pay p.1 (f p) y + fund u L B C K (q * H) (next τ M H p (f p) y)) ∂(T (p.1, f p)) := by
      have := integral_mono (integrable_const (q * v)) ((pay_int p.1 (f p)).add (fund_int B hu mf hb0 (q * H) p)) fun y =>
        (hq _ (next_last E hp hs (f p) y)).trans (le_add_of_nonneg_left (τ.pay_nonneg _ _ _))
      simpa using this
    have h2 := hu.under p
    push_cast; linarith
  | succ j ih =>
    intro p hp hs
    refine le_trans ?_ (fund_step B hu mf hC hb0 hK (q * H + (j + 1)) p)
    have h1 : q * v + (j + 1 : ℕ) * (lam * c.under p.2.2.1) ≤
        ∫ y, (τ.pay p.1 (f p) y + fund u L B C K (q * H + (j + 1)) (next τ M H p (f p) y)) ∂(T (p.1, f p)) := by
      have := integral_mono (integrable_const (q * v + (j + 1 : ℕ) * (lam * c.under p.2.2.1)))
        ((pay_int p.1 (f p)).add (fund_int B hu mf hb0 (q * H + (j + 1)) p)) fun y => by
          have h := ih (next τ M H p (f p) y) (by rw [next_more hp]) (by rw [next_more hp]; exact E.step _ y hs)
          have a0 : 0 ≤ C * (if (next τ M H p (f p) y).2.2.2 = H ∧ bad (next τ M H p (f p) y).2.1 then (1 : ℝ) else 0) :=
            mul_nonneg hC.le (by split_ifs <;> norm_num)
          have a1 := mul_nonneg hK (L.gain_nonneg (next τ M H p (f p) y).2.1 (next τ M H p (f p) y).1 (f (next τ M H p (f p) y)))
          have a2 := τ.pay_nonneg p.1 (f p) y
          have a3 : (next τ M H p (f p) y).2.2.1 = p.2.2.1 := by rw [next_more hp]
          rw [a3] at h
          simp only [Pi.add_apply]; linarith
      simpa using this
    have h2 := hu.under p
    push_cast at h1 ⊢; linarith

variable {η k μ : ℝ} (hη : 0 < η) (hηC : η * C ≤ 1) (hx0 : ∀ z s a, 0 ≤ x z s a) (hk : 0 ≤ k)
  (price : ∀ {z z'} s a, L.Older z z' → L.spent z z' + L.gain z' s a < ℓ → x z s a ≤ k * L.gain z' s a)
  (hμ0 : 0 ≤ μ) (hμ : μ ≤ lam) (hKle : lam * (17 * k / η) + (lam + 1) * (C / ℓ) ≤ K)

/-- What is to be shown of a state with `j` steps of the episode left: the value `v` of each later episode, what the plan `act z` is worth in the world,
and `μ` times the claim above that worth, are in the fund, up to the price `η C² / 4` of the bend. -/
noncomputable def due (T : Kernel (S × A) Y) (c : Claims τ M E) (η C μ : ℝ) (z : Z) (j : ℕ) (R : ℝ) (s : S) : ℝ :=
  μ * (bent η C (R + c.V z j s) + j * c.under z - R - worth τ T (c.act z) j s - η * C ^ 2 / 4) + worth τ T (c.act z) j s

variable [Finite A] [Nonempty A]

include hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hμ0 hμ hKle in
lemma due_step {q : ℕ} (hq : Funds H s0 u L B C K v q) {z : Z} (hz : μ = 0 ∨ ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a))
    {j : ℕ} {p : Full S Z} {R : ℝ} (hp : p.2.2.2 = j + 1) (hs : E.on (j + 1) p.1) (hpz : p.2.2.1 = z) (ho : L.Older z p.2.1) (hR : 0 ≤ R)
    (hRC : R + E.cap (j + 1) p.1 ≤ C)
    (hn : L.spent z p.2.1 + L.gain p.2.1 p.1 (f p) < ℓ → ∀ y,
      due T c η C μ z j (R + τ.pay p.1 (f p) y) (τ.move p.1 (f p) y) + q * v
        ≤ fund u L B C K (q * H + j) (next τ M H p (f p) y) + (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p))) :
    due T c η C μ z (j + 1) R p.1 + q * v + C * (if p.2.2.2 = H ∧ bad p.2.1 then 1 else 0)
      ≤ fund u L B C K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 := by
  have V0 := c.V_nonneg z (j + 1) p.1
  have V1 := c.V_cap z hs
  have g0 := L.gain_nonneg p.2.1 p.1 (f p)
  have ma : ∀ h, Measurable (c.act z h) := fun h => (c.act_meas h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)
  have w0 := ((worth_mem (τ := τ) (T := T) ma (j + 1)).2 p.1).1
  have w1 := worth_le_cap (T := T) ma E (j + 1) p.1 hs
  have wm := worth_mem (τ := τ) (T := T) ma j
  have u0 := c.under_nonneg z
  have cl : 0 ≤ C / ℓ := by positivity
  have lam0 : 0 ≤ lam := hμ0.trans hμ
  by_cases hg : L.spent z p.2.1 + L.gain p.2.1 p.1 (f p) < ℓ
  · have ha : f p = c.act z j p.1 := by rw [hf p (by rw [hpz]; linarith)]; unfold Claims.play; rw [hpz, hp]; rfl
    set a := f p with hadef
    have ip := pay_int (τ := τ) (T := T) p.1 a
    have hn' := hn hg
    have iS : Integrable (fun y => τ.pay p.1 a y + fund u L B C K (q * H + j) (next τ M H p a y)) (T (p.1, a)) :=
      ip.add (fund_int B hu mf hb0 _ p)
    let g : Y → ℝ := fun y => τ.pay p.1 a y + c.V z j (τ.move p.1 a y)
    have mg : Measurable g := (pay_meas' _ _).add ((V_meas' c z j).comp (move_meas' _ _))
    have gn : ∀ y, 0 ≤ g y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have gR : ∀ y, R + g y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs
      change R + (τ.pay p.1 a y + c.V z j (τ.move p.1 a y)) ≤ C; linarith
    have mb : Measurable fun y => bent η C (R + g y) := (mg.const_add R).add ((((mg.const_add R).sub_const _).pow_const 2).const_mul η)
    have ib : Integrable (fun y => bent η C (R + g y)) (T (p.1, a)) := bdd_int mb (B := C + η * C ^ 2 / 4) fun y => by
      rw [abs_of_nonneg ((add_nonneg hR (gn y)).trans (le_bent hη.le _))]
      exact (bent_le hη.le (add_nonneg hR (gn y)) (gR y)).trans (by linarith [gR y])
    have iw : Integrable (fun y => worth τ T (c.act z) j (τ.move p.1 a y)) (T (p.1, a)) :=
      bdd_int (wm.1.comp (move_meas' p.1 a)) fun y => by rw [abs_of_nonneg (wm.2 _).1]; exact (wm.2 _).2
    have ew : worth τ T (c.act z) (j + 1) p.1 = ∫ y, τ.pay p.1 a y ∂(T (p.1, a)) + ∫ y, worth τ T (c.act z) j (τ.move p.1 a y) ∂(T (p.1, a)) := by
      rw [worth, ← ha, integral_add ip iw]
    -- the claim, one step on
    have sc : μ * bent η C (R + c.V z (j + 1) p.1) ≤ μ * (∫ y, bent η C (R + g y) ∂(T (p.1, a)) + 17 * x z p.1 a / η + 2 * exceed x c z j p.1) := by
      rcases hz with h0 | hz
      · rw [h0]; simp
      refine mul_le_mul_of_nonneg_left (step_cost (hz p.1 a) (hx0 _ _ _) hη hηC mg gn (fun y => by linarith [gR y]) hR V0 (by linarith) gR
        (exceed_mem hC.le z j p.1).1 ?_) hμ0
      have : c.V z (j + 1) p.1 - aim τ M x c.V z j p.1 (c.act z j p.1) ≤ exceed x c z j p.1 := le_max_right _ _
      rw [← ha] at this; unfold aim at this; linarith
    have s3 : μ * (∫ y, bent η C (R + g y) ∂(T (p.1, a)) + j * c.under z - R - worth τ T (c.act z) (j + 1) p.1 - η * C ^ 2 / 4)
        + worth τ T (c.act z) (j + 1) p.1 + q * v
        ≤ ∫ y, (τ.pay p.1 a y + fund u L B C K (q * H + j) (next τ M H p a y)) ∂(T (p.1, a))
          + (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 a) := by
      have j4 : Integrable (fun y => bent η C (R + g y) - τ.pay p.1 a y) (T (p.1, a)) := ib.sub ip
      have j2 : Integrable (fun y => μ * (bent η C (R + g y) - τ.pay p.1 a y - worth τ T (c.act z) j (τ.move p.1 a y))) (T (p.1, a)) :=
        (j4.sub iw).const_mul μ
      have j3 : Integrable (fun y => τ.pay p.1 a y + worth τ T (c.act z) j (τ.move p.1 a y)) (T (p.1, a)) := ip.add iw
      have j1 : Integrable (fun y => μ * (bent η C (R + g y) - τ.pay p.1 a y - worth τ T (c.act z) j (τ.move p.1 a y))
          + (τ.pay p.1 a y + worth τ T (c.act z) j (τ.move p.1 a y))) (T (p.1, a)) := j2.add j3
      have := integral_mono (j1.add (integrable_const (μ * (j * c.under z - R - η * C ^ 2 / 4) + q * v)))
        (iS.add (integrable_const ((lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 a)))) fun y => by
          have h := hn' y
          unfold due at h
          rw [add_assoc R] at h
          simp only [Pi.add_apply, g]
          linarith
      rw [integral_add' j1 (integrable_const _), integral_add' iS (integrable_const _),
        integral_add j2 j3, integral_const_mul, integral_sub j4 iw, integral_sub ib ip,
        integral_add ip iw] at this
      simp only [integral_const, probReal_univ, one_smul] at this
      rw [ew]
      linarith
    have s4 := fund_step B hu mf hC hb0 hK (q * H + j) p
    have s5 := price p.1 a ho hg
    have s6 : 17 * x z p.1 a / η ≤ 17 * k / η * L.gain p.2.1 p.1 a := by
      rw [div_mul_eq_mul_div, div_le_div_iff_of_pos_right hη]; linarith
    have er : lam * (2 * exceed x c z j p.1 + c.under z) ≤ u p := by
      have h := hu.err p (by rw [hpz]; linarith)
      rw [hpz, hp] at h; exact h
    have o0 := (exceed_mem (x := x) (c := c) hC.le z j p.1).1
    have er' : μ * (2 * exceed x c z j p.1 + c.under z) ≤ u p := (mul_le_mul_of_nonneg_right hμ (by positivity)).trans er
    have x0 : 0 ≤ 17 * x z p.1 a / η := by have := hx0 z p.1 a; positivity
    have s7 : μ * (17 * x z p.1 a / η) ≤ lam * (17 * k / η) * L.gain p.2.1 p.1 a := by
      rw [mul_assoc]; exact (mul_le_mul_of_nonneg_right hμ x0).trans (mul_le_mul_of_nonneg_left s6 lam0)
    have s8 := mul_le_mul_of_nonneg_right hKle g0
    rw [← hadef] at s4
    have e1 : (q * H + (j + 1)) = q * H + j + 1 := by ring
    rw [e1]
    unfold due
    push_cast; linarith
  · have h1 := bent_le (C := C) hη.le (add_nonneg hR V0) (by linarith)
    have h2 := fund_floor B hu mf hC hb0 hK hq j p hp hs
    have h3 : C ≤ C / ℓ * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
    have h3' := mul_le_mul_of_nonneg_left h3 (show 0 ≤ lam + 1 by linarith)
    have h4 := c.V_le z (j + 1) p.1
    have h5 : 0 ≤ lam * (17 * k / η) * L.gain p.2.1 p.1 (f p) := by positivity
    have s8 := mul_le_mul_of_nonneg_right hKle g0
    rw [hpz] at h2
    have u1 : 0 ≤ ((j + 1 : ℕ) : ℝ) * c.under z := mul_nonneg (Nat.cast_nonneg _) u0
    have k1 : due T c η C μ z (j + 1) R p.1 ≤ lam * (C + (j + 1 : ℕ) * c.under z) + C := by
      unfold due
      have a1 : bent η C (R + c.V z (j + 1) p.1) + (j + 1 : ℕ) * c.under z - R - worth τ T (c.act z) (j + 1) p.1 - η * C ^ 2 / 4
          ≤ C + (j + 1 : ℕ) * c.under z := by linarith
      have a2 := mul_le_mul_of_nonneg_left a1 hμ0
      have a3 := mul_le_mul_of_nonneg_right hμ (show 0 ≤ C + (j + 1 : ℕ) * c.under z by linarith)
      linarith
    linarith

include hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hμ0 hμ hKle in
/-- **Inside an episode**, of an agent that follows the plan of the episode's first memory until that is spent, and any plan from then on. -/
lemma due_le {q : ℕ} (hq : Funds H s0 u L B C K v q) {z : Z} (hz : μ = 0 ∨ ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a)) : ∀ j p R,
    p.2.2.2 = j + 1 → E.on (j + 1) p.1 → p.2.2.1 = z → L.Older z p.2.1 → 0 ≤ L.spent z p.2.1 → 0 ≤ R → R + E.cap (j + 1) p.1 ≤ C →
    due T c η C μ z (j + 1) R p.1 + q * v + C * (if p.2.2.2 = H ∧ bad p.2.1 then 1 else 0)
      ≤ fund u L B C K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 := by
  have lam0 : 0 ≤ lam := hμ0.trans hμ
  intro j
  induction j with
  | zero =>
    intro p R hp hs hpz ho hs0 hR hRC
    refine due_step B hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hμ0 hμ hKle hq hz hp hs hpz ho hR hRC fun _ y => ?_
    have h1 := hq _ (next_last (τ := τ) (M := M) E hp hs (f p) y)
    have h2 := E.cap_step (f p) y hs
    have h3 := E.cap_nonneg 0 (τ.move p.1 (f p) y)
    have h4 := τ.pay_nonneg p.1 (f p) y
    have h5 := bent_le (C := C) hη.le (add_nonneg hR h4) (by linarith)
    have h6 : 0 ≤ (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (L.gain_nonneg _ _ _))
    unfold due worth
    rw [c.V_zero, add_zero, Nat.cast_zero, zero_mul, add_zero, add_zero, add_zero]
    have h7 := mul_nonneg hμ0 (show 0 ≤ (R + τ.pay p.1 (f p) y + η * C ^ 2 / 4) - bent η C (R + τ.pay p.1 (f p) y) by linarith)
    linarith
  | succ j ih =>
    intro p R hp hs hpz ho hs0 hR hRC
    refine due_step B hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hμ0 hμ hKle hq hz hp hs hpz ho hR hRC fun _ y => ?_
    have en := next_more (τ := τ) (M := M) (H := H) hp (f p) y
    have h1 := ih (next τ M H p (f p) y) (R + τ.pay p.1 (f p) y) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hpz)
      (by rw [en]; exact L.older_step _ _ y ho) (by rw [en]; dsimp only; rw [L.spent_step]; exact add_nonneg hs0 (L.gain_nonneg _ _ _))
      (add_nonneg hR (τ.pay_nonneg _ _ _)) (by rw [en]; have := E.cap_step (f p) y hs; dsimp only; linarith)
    have a0 : 0 ≤ C * (if (next τ M H p (f p) y).2.2.2 = H ∧ bad (next τ M H p (f p) y).2.1 then (1 : ℝ) else 0) :=
      mul_nonneg hC.le (by split_ifs <;> norm_num)
    have e1 : (next τ M H p (f p) y).1 = τ.move p.1 (f p) y := by rw [en]
    rw [next_live] at a0
    rw [next_live, L.spent_step, e1] at h1
    linarith

include hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hKle in
/-- **Episode by episode.** Let `v` be at most the best pay of an episode, and, for every memory that is not bad, at most a mix of what its plan is
worth and what the critic claims for it less the price of the bend. Then every episode earns `v`, up to what the fund charges. -/
theorem funds (hH : 0 < H) (hlam : 0 ≤ lam) (hr : Raises x c) (hbad : ∀ z, ¬bad z → ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a))
    (hv : v ≤ Frozen.best τ T H s0)
    (hmix : ∀ z, ¬bad z → ∃ μ, 0 ≤ μ ∧ μ ≤ lam ∧
      v ≤ μ * (Frozen.best τ T H s0 - worth τ T (c.act z) H s0 - η * C ^ 2 / 4) + worth τ T (c.act z) H s0) (q : ℕ) :
    Funds H s0 u L B C K v q := by
  induction q with
  | zero =>
    intro p _
    rw [Nat.cast_zero, zero_mul, Nat.zero_mul]
    unfold fund
    exact add_nonneg (add_nonneg le_rfl (mul_nonneg hC.le (B.nonneg _ _))) (mul_nonneg hK (L.room_nonneg _ _))
  | succ q ih =>
    intro p hp
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    obtain ⟨h1, h2, h3⟩ := hp
    have on : E.on (j + 1) p.1 := h1 ▸ E.start
    have en : (q + 1) * (j + 1) = q * (j + 1) + (j + 1) := by ring
    rw [en]
    have go : ∀ μ, 0 ≤ μ → μ ≤ lam → (μ = 0 ∨ ∀ s a, Near (M.guess (p.2.1, (s, a))) (T (s, a)) (x p.2.1 s a)) →
        due T c η C μ p.2.1 (j + 1) 0 p.1 + q * v + C * (if p.2.2.2 = j + 1 ∧ bad p.2.1 then 1 else 0) ≤ fund u L B C K (q * (j + 1) + (j + 1)) p :=
      fun μ h0 hl hz => by
        have := due_le (μ := μ) B hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price h0 hl hKle ih hz j p 0 h3 on h2 (L.older_refl _) (L.spent_self _).ge le_rfl
          (by rw [zero_add]; exact E.cap_le on)
        rwa [L.spent_self, mul_zero, add_zero] at this
    have ma : ∀ h, Measurable (c.act p.2.1 h) := fun h => (c.act_meas h).comp (f := fun s => (p.2.1, s)) (measurable_const.prodMk measurable_id)
    by_cases hb : bad p.2.1
    · have := go 0 le_rfl hlam (Or.inl rfl)
      rw [ite_eq_left ⟨h3, hb⟩] at this
      have w0 := ((worth_mem (τ := τ) (T := T) ma (j + 1)).2 p.1).1
      have bC := (best_le_cap (T := T) E (j + 1) s0 E.start).trans (E.cap_le E.start)
      unfold due at this
      push_cast at this ⊢; linarith
    · obtain ⟨μ, m0, m1, hm⟩ := hmix _ hb
      have := go μ m0 m1 (Or.inr (hbad _ hb))
      have o := claims_best (E := E) hr (hbad _ hb) (j + 1) s0 E.start
      rw [ite_eq_right (fun h => hb h.2)] at this
      unfold due at this
      have b := le_bent (C := C) hη.le (0 + c.V p.2.1 (j + 1) p.1)
      rw [h1] at this b
      have k : Frozen.best τ T (j + 1) s0 - worth τ T (c.act p.2.1) (j + 1) s0 - η * C ^ 2 / 4 ≤
          bent η C (0 + c.V p.2.1 (j + 1) s0) + (j + 1 : ℕ) * c.under p.2.1 - 0 - worth τ T (c.act p.2.1) (j + 1) s0 - η * C ^ 2 / 4 := by linarith
      have k' := mul_le_mul_of_nonneg_left k m0
      push_cast at this k' ⊢; linarith

/-! #### Where a wrong action costs at least `Δ` -/

/-- What action `a` is worth with `h` steps after it, if all goes on as well as can be. -/
noncomputable def look (τ : Task S A Y) (T : Kernel (S × A) Y) (h : ℕ) (s : S) (a : A) : ℝ :=
  ∫ y, (τ.pay s a y + Frozen.best τ T h (τ.move s a y)) ∂(T (s, a))

/-- **A world with a gap.** At every step and state that `E.on` allows, which may be more than are ever reached, an action is best or falls short by at least `Δ`. -/
def Gap (E : Rounds τ H s0 C) (T : Kernel (S × A) Y) (Δ : ℝ) : Prop :=
  ∀ h s a, h < H → E.on (h + 1) s → look τ T h s a = Frozen.best τ T (h + 1) s ∨ look τ T h s a ≤ Frozen.best τ T (h + 1) s - Δ

lemma best_int (h : ℕ) (s : S) (a : A) : Integrable (fun y => τ.pay s a y + Frozen.best τ T h (τ.move s a y)) (T (s, a)) :=
  (pay_int s a).add (bdd_int ((best_mem (τ := τ) (T := T) h).1.comp (move_meas' s a)) fun y => by
    rw [abs_of_nonneg ((best_mem (τ := τ) (T := T) h).2 _).1]; exact ((best_mem (τ := τ) (T := T) h).2 _).2)

lemma look_le (h : ℕ) (s : S) (a : A) : look τ T h s a ≤ Frozen.best τ T (h + 1) s :=
  le_ciSup (f := fun a => look τ T h s a) (Set.finite_range _).bddAbove a

lemma worth_le_look {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) (hb : ∀ s, worth τ T g h s ≤ Frozen.best τ T h s) (s : S) :
    worth τ T g (h + 1) s ≤ look τ T h s (g h s) :=
  integral_mono ((pay_int s _).add (bdd_int ((worth_mem (τ := τ) (T := T) hg h).1.comp (move_meas' s _)) fun y => by
    rw [abs_of_nonneg ((worth_mem (τ := τ) (T := T) hg h).2 _).1]; exact ((worth_mem (τ := τ) (T := T) hg h).2 _).2)) (best_int h s _)
    fun y => add_le_add_right (hb _) _

/-- No plan beats the best. -/
lemma worth_le_best {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) : ∀ h s, worth τ T g h s ≤ Frozen.best τ T h s
  | 0, _ => le_rfl
  | h + 1, s => (worth_le_look hg (worth_le_best hg h) s).trans (look_le h s _)

/-- With finitely many states allowed by `E.on`, every world has a gap. -/
theorem exists_gap (hC : 0 < C) (hfin : {p : ℕ × S | p.1 < H ∧ E.on (p.1 + 1) p.2}.Finite) : ∃ Δ, 0 < Δ ∧ Δ ≤ C ∧ Gap E T Δ := by
  let d : (ℕ × S) × A → ℝ := fun p => Frozen.best τ T (p.1.1 + 1) p.1.2 - look τ T p.1.1 p.1.2 p.2
  have fin := ((hfin.prod (Set.finite_univ (α := A))).image d).inter_of_left (Set.Ioi 0)
  obtain ⟨Δ, hm, hle⟩ := Set.exists_min_image _ id (fin.insert C) ⟨C, Set.mem_insert _ _⟩
  refine ⟨Δ, ?_, hle C (Set.mem_insert _ _), fun h s a hh hs => ?_⟩
  · rcases hm with rfl | hm
    · exact hC
    · exact hm.2
  · rcases (look_le (τ := τ) (T := T) h s a).eq_or_lt with e | e
    · exact Or.inl e
    · right
      have := hle (d ((h, s), a)) (Set.mem_insert_of_mem _ ⟨⟨((h, s), a), ⟨⟨hh, hs⟩, Set.mem_univ _⟩, rfl⟩, sub_pos.2 e⟩)
      simp only [d, id] at this; linarith

include hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hKle in
/-- **Inside an episode in a world with a gap.** As long as the actions are best the claim is not needed. At the first that is not, the rest of the
episode loses at least `Δ` in the mean, and a third of that pays for the bend. -/
lemma seek_le {q : ℕ} {Δ : ℝ} (hq : Funds H s0 u L B C K v q) (hr : Raises x c) {z : Z} (hz : ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a))
    (hlam : 4 / 3 ≤ lam) (hgap : Gap E T Δ) (hΔ : η * C ^ 2 ≤ Δ) : ∀ j p, j < H →
    p.2.2.2 = j + 1 → E.on (j + 1) p.1 → p.2.2.1 = z → L.Older z p.2.1 → 0 ≤ L.spent z p.2.1 →
    Frozen.best τ T (j + 1) p.1 + q * v + C * (if p.2.2.2 = H ∧ bad p.2.1 then 1 else 0)
      ≤ fund u L B C K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 := by
  have ma : ∀ h, Measurable (c.act z h) := fun h => (c.act_meas h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)
  have cl : 0 ≤ C / ℓ := by positivity
  have lam0 : 0 ≤ lam := by linarith
  -- one step, if what is left after it is paid for
  have step : ∀ j p, j < H → p.2.2.2 = j + 1 → E.on (j + 1) p.1 → p.2.2.1 = z → L.Older z p.2.1 → 0 ≤ L.spent z p.2.1 →
      (∀ y, Frozen.best τ T j (τ.move p.1 (f p) y) + q * v ≤
        fund u L B C K (q * H + j) (next τ M H p (f p) y) + (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p))) →
      Frozen.best τ T (j + 1) p.1 + q * v + C * (if p.2.2.2 = H ∧ bad p.2.1 then 1 else 0)
        ≤ fund u L B C K (q * H + (j + 1)) p + (lam + 1) * (C / ℓ) * L.spent z p.2.1 := by
    intro j p hj hp hs hpz ho hs0 hn
    have g0 := L.gain_nonneg p.2.1 p.1 (f p)
    have s8 := mul_le_mul_of_nonneg_right hKle g0
    have s9 : 0 ≤ lam * (17 * k / η) * L.gain p.2.1 p.1 (f p) := by positivity
    have bC := (best_le_cap (T := T) E (j + 1) p.1 hs).trans (E.cap_le hs)
    by_cases hg : L.spent z p.2.1 + L.gain p.2.1 p.1 (f p) < ℓ
    · have ha : f p = c.act z j p.1 := by rw [hf p (by rw [hpz]; linarith)]; unfold Claims.play; rw [hpz, hp]; rfl
      rcases hgap j p.1 (f p) hj hs with h | h
      · have iS : Integrable (fun y => τ.pay p.1 (f p) y + fund u L B C K (q * H + j) (next τ M H p (f p) y)) (T (p.1, f p)) :=
          (pay_int _ _).add (fund_int B hu mf hb0 _ p)
        have := integral_mono ((best_int (τ := τ) (T := T) j p.1 (f p)).add (integrable_const (q * v)))
          (iS.add (integrable_const ((lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p))))) fun y => by
            have := hn y; simp only [Pi.add_apply]; linarith
        rw [integral_add' (best_int j p.1 (f p)) (integrable_const _), integral_add' iS (integrable_const _)] at this
        simp only [integral_const, probReal_univ, one_smul] at this
        change look τ T j p.1 (f p) + _ ≤ _ at this
        have s4 := fund_step B hu mf hC hb0 hK (q * H + j) p
        have un := hu.nonneg p
        have e1 : q * H + (j + 1) = q * H + j + 1 := by ring
        rw [h] at this
        rw [e1]; linarith
      · have d := due_le (μ := 4 / 3) B hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price (by norm_num) hlam hKle hq (Or.inr hz) j p 0 hp hs hpz ho hs0 le_rfl
          (by rw [zero_add]; exact E.cap_le hs)
        have o := claims_best (E := E) hr hz (j + 1) p.1 hs
        have w := worth_le_look (τ := τ) (T := T) ma (worth_le_best ma j) p.1
        rw [← ha] at w
        have b := le_bent (C := C) hη.le (0 + c.V z (j + 1) p.1)
        unfold due at d
        linarith
    · have h2 := fund_floor B hu mf hC hb0 hK hq j p hp hs
      have h3 : C ≤ C / ℓ * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
      have h4 := mul_nonneg lam0 (hC.le.trans h3)
      have u1 : 0 ≤ ((j + 1 : ℕ) : ℝ) * (lam * c.under p.2.2.1) := mul_nonneg (Nat.cast_nonneg _) (mul_nonneg lam0 (c.under_nonneg _))
      linarith
  intro j
  induction j with
  | zero =>
    intro p hj hp hs hpz ho hs0
    refine step 0 p hj hp hs hpz ho hs0 fun y => ?_
    have h1 := hq _ (next_last (τ := τ) (M := M) E hp hs (f p) y)
    have h6 : 0 ≤ (lam + 1) * (C / ℓ) * (L.spent z p.2.1 + L.gain p.2.1 p.1 (f p)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (L.gain_nonneg _ _ _))
    change 0 + _ ≤ _
    rw [add_zero]; linarith
  | succ j ih =>
    intro p hj hp hs hpz ho hs0
    refine step (j + 1) p hj hp hs hpz ho hs0 fun y => ?_
    have en := next_more (τ := τ) (M := M) (H := H) hp (f p) y
    have h1 := ih (next τ M H p (f p) y) (by omega) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hpz)
      (by rw [en]; exact L.older_step _ _ y ho) (by rw [en]; dsimp only; rw [L.spent_step]; exact add_nonneg hs0 (L.gain_nonneg _ _ _))
    have a0 : 0 ≤ C * (if (next τ M H p (f p) y).2.2.2 = H ∧ bad (next τ M H p (f p) y).2.1 then (1 : ℝ) else 0) :=
      mul_nonneg hC.le (by split_ifs <;> norm_num)
    have e1 : (next τ M H p (f p) y).1 = τ.move p.1 (f p) y := by rw [en]
    rw [next_live] at a0
    rw [next_live, L.spent_step, e1] at h1
    linarith

include hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hKle in
/-- **Episode by episode in a world with a gap.** Every episode earns the best there is, up to what the fund charges. -/
theorem seek_funds {Δ : ℝ} (hH : 0 < H) (hlam : 4 / 3 ≤ lam) (hr : Raises x c)
    (hbad : ∀ z, ¬bad z → ∀ s a, Near (M.guess (z, (s, a))) (T (s, a)) (x z s a)) (hgap : Gap E T Δ) (hΔ : η * C ^ 2 ≤ Δ) (q : ℕ) :
    Funds H s0 u L B C K (Frozen.best τ T H s0) q := by
  induction q with
  | zero =>
    intro p _
    rw [Nat.cast_zero, zero_mul, Nat.zero_mul]
    unfold fund
    exact add_nonneg (add_nonneg le_rfl (mul_nonneg hC.le (B.nonneg _ _))) (mul_nonneg hK (L.room_nonneg _ _))
  | succ q ih =>
    intro p hp
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    obtain ⟨h1, h2, h3⟩ := hp
    have on : E.on (j + 1) p.1 := h1 ▸ E.start
    have en : (q + 1) * (j + 1) = q * (j + 1) + (j + 1) := by ring
    rw [en]
    by_cases hb : bad p.2.1
    · have h := fund_floor B hu mf hC hb0 hK ih j p h3 on
      rw [ite_eq_left ⟨h3, hb⟩] at h
      have bC := (best_le_cap (T := T) E (j + 1) s0 E.start).trans (E.cap_le E.start)
      have u1 : 0 ≤ ((j + 1 : ℕ) : ℝ) * (lam * c.under p.2.2.1) := mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (by linarith) (c.under_nonneg _))
      have g1 := mul_nonneg hK (L.gain_nonneg p.2.1 p.1 (f p))
      push_cast at h u1 ⊢; linarith
    · have h := seek_le B hu mf hf hC hb0 hK hℓ hη hηC hx0 hk price hKle ih hr (hbad _ hb) hlam hgap hΔ j p (by omega) h3 on h2 (L.older_refl _)
        (L.spent_self _).ge
      rw [L.spent_self, mul_zero, add_zero, ite_eq_right (fun h => hb h.2), h1] at h
      push_cast at h ⊢; linarith

end Life

/-! ### 4. A Gaussian memory: what a step teaches, and how often an episode starts from a memory that is too far off -/

section KDA

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C β L ℓ q c θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

variable (G) in
/-- The squared error to allow for: `β` times the variance of the prediction that comes from the weights, in units of the noise. -/
noncomputable def allow (β : ℝ) (z : Bel k m Λ) (s : S) (a : A) : ℝ := β * width G z s a / G.v

variable (G Q) in
/-- The memory of the rule. It grants no bonus of its own; the critic's target `aim` does. -/
noncomputable abbrev notebook : Memo S A (m → ℝ) (Bel k m Λ) := kdaMemo G 0 le_rfl Q

lemma allow_nonneg (hβ : 0 ≤ β) (z : Bel k m Λ) (s : S) (a : A) : 0 ≤ allow G β z s a :=
  div_nonneg (mul_nonneg hβ (width_nonneg G z s a)) G.v_pos.le

lemma allow_meas : Measurable fun p : Bel k m Λ × (S × A) => allow G β p.1 p.2.1 p.2.2 := by
  have hP : Measurable fun p : Bel k m Λ × (S × A) => p.1.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst.fst
  have hφ : Measurable fun p : Bel k m Λ × (S × A) => G.φ p.2.1 p.2.2 := G.φ_meas.comp measurable_snd
  exact ((meas_dot hφ (meas_mulVec hP hφ)).const_mul _).div_const _

/-- What each step teaches, and what is left to learn, kept as for the rule with a variance bonus. -/
noncomputable def book (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (Q : Notes S A (m → ℝ) Λ) (W : m → k → ℝ) :
    Ledger (notebook G Q) (world G W) 0 0 ℓ :=
  let K := kdaLedger (G := G) one_pos hℓ hL hL0 Q W one_pos
  { e := fun _ => 1
    e_pos := fun _ => one_pos
    K := fun z s a => swapCost G.v (G.φ s a) W (mean z)
    stand := fun z s a => gauss_stand G 0 le_rfl Q W z s a
    cost := fun z s a => by
      have : (notebook G Q).bonus z s a = 0 := by change 0 / (2 * G.v) * width G z s a = 0; rw [zero_div, zero_mul]
      rw [this, zero_mul, mul_zero]
    gain := K.gain
    gain_nonneg := K.gain_nonneg
    room := K.room
    room_meas := K.room_meas
    room_nonneg := K.room_nonneg
    room_step := K.room_step
    Older := K.Older
    older_refl := K.older_refl
    older_step := K.older_step
    spent := K.spent
    spent_self := K.spent_self
    spent_step := K.spent_step
    price := fun {z z'} s a _ _ => by
      have : (notebook G Q).bonus z s a = 0 := by change 0 / (2 * G.v) * width G z s a = 0; rw [zero_div, zero_mul]
      rw [this, zero_mul] }

lemma allow_price (hβ : 0 ≤ β) (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) {z z' : Bel k m Λ} (s : S) (a : A)
    (h : (book hℓ hL hL0 Q W).Older z z') (h2 : (book hℓ hL hL0 Q W).spent z z' + (book hℓ hL hL0 Q W).gain z' s a < ℓ) :
    allow G β z s a ≤ 2 * β * slack ℓ * (book hℓ hL hL0 Q W).gain z' s a := by
  have hv := G.v_pos
  have := bonus_price hv zero_le_one hℓ z.1.1.2 z'.1.1.2 (G.φ s a) h.1 h.2 h2
  have h3 := mul_le_mul_of_nonneg_left this (show 0 ≤ 2 * β by linarith)
  change allow G β z s a ≤ 2 * β * slack ℓ * Real.log (1 + G.φ s a ⬝ᵥ z'.1.1.1 *ᵥ G.φ s a / G.v)
  have e : 2 * β * (1 / (2 * G.v) * (G.φ s a ⬝ᵥ z.1.1.1 *ᵥ G.φ s a)) = allow G β z s a := by unfold allow width; field_simp
  rw [e] at h3; linarith

/-- A memory whose distance to the world, looked at from any side, is at most `β`, gives every step enough bonus. -/
lemma allow_near (F : Fan m q c) (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c) (W : m → k → ℝ) {z : Bel k m Λ} (hz : ¬β < gauge F θ W z)
    (s : S) (a : A) : Near ((notebook G Q).guess (z, (s, a))) (world G W (s, a)) (allow G β z s a) := by
  have hv := G.v_pos
  have e : (notebook G Q).guess (z, (s, a)) = world G (mean z) (s, a) := rfl
  rw [e]
  refine (near G (mean z) W s a).mono ?_
  have h1 := gauge_cost (G := G) F hθ hq hc W z s a
  have h2 : swapCost G.v (G.φ s a) (mean z) W = swapCost G.v (G.φ s a) W (mean z) := by
    unfold swapCost; congr 1; refine Finset.sum_congr rfl fun j _ => ?_
    rw [dotProduct_sub, dotProduct_sub]; ring
  have h3 : (2 * G.v)⁻¹ * (width G z s a * gauge F θ W z) ≤ (2 * G.v)⁻¹ * (width G z s a * β) :=
    mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (not_lt.1 hz) (width_nonneg G z s a)) (by positivity)
  have h4 : 2 * ((2 * G.v)⁻¹ * (width G z s a * β)) = allow G β z s a := by unfold allow; field_simp
  rw [h2]; linarith

/-- One if the memory is further from the world than the rule allows for, else zero. -/
noncomputable def flag (F : Fan m q c) (θ β : ℝ) (p : (m → k → ℝ) × Bel k m Λ) : ℝ := if β < gauge F θ p.1 p.2 then 1 else 0

lemma flag_meas (F : Fan m q c) : Measurable (flag F θ β : (m → k → ℝ) × Bel k m Λ → ℝ) := by
  have mE : Measurable fun p : (m → k → ℝ) × Bel k m Λ => gauge F θ p.1 p.2 := ((Real.measurable_log.comp (soft_meas F)).add_const _).const_mul _
  exact Measurable.ite (measurableSet_lt measurable_const mE) measurable_const measurable_const

lemma flag_mem (F : Fan m q c) (p : (m → k → ℝ) × Bel k m Λ) : 0 ≤ flag F θ β p ∧ flag F θ β p ≤ 1 := by unfold flag; split_ifs <;> norm_num

/-- How rare a flag is, by Markov's inequality for the exponential. -/
noncomputable def rare (q c θ β : ℝ) : ℝ := (c * Real.exp (θ * q * β / 2))⁻¹

lemma flag_le (F : Fan m q c) (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c) (W : m → k → ℝ) (z : Bel k m Λ) :
    flag F θ β (W, z) ≤ rare q c θ β * soft F θ W z := by
  have s1 := one_le_soft F hθ.le W z
  have r0 : 0 < c * Real.exp (θ * q * β / 2) := by positivity
  unfold flag rare
  split_ifs with h
  · rw [inv_mul_eq_div, one_le_div r0]
    have h1 : θ * q * β / 2 < Real.log (soft F θ W z) + Real.log (1 / c) := by
      change β < 2 / (θ * q) * (Real.log (soft F θ W z) + Real.log (1 / c)) at h
      rw [div_mul_eq_mul_div, lt_div_iff₀ (by positivity)] at h; linarith
    have h2 := Real.exp_lt_exp.2 h1
    rw [Real.exp_add, Real.exp_log (by linarith), Real.exp_log (by positivity), mul_one_div, lt_div_iff₀ hc] at h2
    linarith
  · positivity

variable [Finite A] [Nonempty A] (F : Fan m q c) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)

lemma strew_flag (W : m → k → ℝ) (n : ℕ) (p : Full S (Bel k m Λ)) :
    strew G τ H Q (flag F θ β) le_rfl f n (W, p) ≤ starts H n p.2.2.2 := by
  induction n generalizing p with
  | zero => simp [strew]
  | succ n ih =>
    rw [strew, starts]; push_cast
    refine add_le_add ?_ ?_
    · split_ifs
      · exact ENNReal.ofReal_le_one.2 (flag_mem F _).2
      · exact le_rfl
    · refine (lintegral_mono fun y => ih _).trans ?_
      simp only [next_clock]
      rw [lintegral_const, measure_univ, mul_one]

variable (G Q τ H) in
/-- The mean number of episodes among the next `n` steps that start from a memory further from the world `W` than the rule allows for. -/
noncomputable def crowd (F : Fan m q c) (θ β : ℝ) (f : Full S (Bel k m Λ) → A) (n : ℕ) (p : Full S (Bel k m Λ)) (W : m → k → ℝ) : ℝ :=
  (strew G τ H Q (flag F θ β) le_rfl f n (W, p)).toReal

open scoped Classical in
/-- The flags are counted. -/
noncomputable def counted (W : m → k → ℝ) : Count τ (notebook G Q) H (world G W) (fun z => β < gauge F θ W z) f :=
  have fin : ∀ n x, strew G τ H Q (flag F θ β) le_rfl f n (W, x) ≠ ∞ := fun n x =>
    ne_top_of_le_ne_top (ENNReal.natCast_ne_top _) (strew_flag F W n x)
  have ms : ∀ n x, Measurable fun y => strew G τ H Q (flag F θ β) le_rfl f n (W, next τ (notebook G Q) H x (f x) y) := fun n x =>
    (strew_next (G := G) (τ := τ) (H := H) (Q := Q) le_rfl mf n (strew_meas (flag_meas F) le_rfl mf n)).comp (f := fun y => ((W, x), y))
      (measurable_const.prodMk measurable_id)
  have lik : ∀ n x, ∫⁻ y, strew G τ H Q (flag F θ β) le_rfl f n (W, next τ (notebook G Q) H x (f x) y) ∂(world G W (x.1, f x)) ≤
      strew G τ H Q (flag F θ β) le_rfl f (n + 1) (W, x) := fun n x => le_add_self
  { acc := fun n p => crowd G τ H Q F θ β f n p W
    nonneg := fun n x => ENNReal.toReal_nonneg
    int := fun n x => integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin _ _) (lik n x))
    step := fun n x => by
      unfold crowd
      rw [integral_toReal (ms n x).aemeasurable (Filter.Eventually.of_forall fun y => (fin _ _).lt_top)]
      have s1 : strew G τ H Q (flag F θ β) le_rfl f (n + 1) (W, x) = (if x.2.2.2 = H then ENNReal.ofReal (flag F θ β (W, x.2.1)) else 0)
        + ∫⁻ y, strew G τ H Q (flag F θ β) le_rfl f n (W, next τ (notebook G Q) H x (f x) y) ∂(world G W (x.1, f x)) := rfl
      rw [s1, ENNReal.toReal_add (by split_ifs <;> simp) (ne_top_of_le_ne_top (fin _ _) (lik n x))]
      refine le_of_eq (congrArg (· + _) ?_)
      by_cases h1 : x.2.2.2 = H <;> by_cases h2 : β < gauge F θ W x.2.1 <;> simp [h1, h2, flag] }

lemma crowd_le (hH : 0 < H) (N : ℕ) (z : Bel k m Λ) (W : m → k → ℝ) : crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W ≤ N := by
  have := ENNReal.toReal_mono (ENNReal.natCast_ne_top _) (strew_flag (G := G) (τ := τ) (H := H) (Q := Q) (f := f) (θ := θ) (β := β) F W (N * H) (s0, z, z, H))
  rw [ENNReal.toReal_natCast] at this
  dsimp only at this
  rwa [starts_eq hH] at this

include mf in
lemma crowd_meas (n : ℕ) (p : Full S (Bel k m Λ)) : Measurable (crowd G τ H Q F θ β f n p) :=
  ((strew_meas (G := G) (τ := τ) (H := H) (Q := Q) (flag_meas F) le_rfl mf n).comp (f := fun W => (W, p)) (measurable_id.prodMk measurable_const)).ennreal_toReal

include mf in
/-- **Worlds drawn from the prior are seldom far from the memory**, at any episode start, whatever the agent does. -/
lemma crowd_mean (hθ : 0 < θ) (h1 : θ < 1) (hq : 0 < q) (hc : 0 < c) (hH : 0 < H) (N : ℕ) (z : Bel k m Λ) :
    Integrable (crowd G τ H Q F θ β f (N * H) (s0, z, z, H)) (drawn G z s0) ∧
      ∫ W, crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W ∂(drawn G z s0) ≤ N * (rare q c θ β * (√(1 - θ))⁻¹ ^ Fintype.card k) := by
  have r0 : 0 ≤ rare q c θ β := by unfold rare; positivity
  set b := rare q c θ β * (√(1 - θ))⁻¹ ^ Fintype.card k with hb
  have b0 : 0 ≤ b := by positivity
  have hm : ∀ (z : Bel k m Λ) (s : S), ∫⁻ W, ENNReal.ofReal (flag F θ β (W, z)) ∂(drawn G z s) ≤ ENNReal.ofReal b := fun z s => by
    refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (flag_le F hθ hq hc W z)).trans ?_
    simp only [ENNReal.ofReal_mul r0]
    rw [lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, soft_mean F hθ.le h1 z s, hb, ENNReal.ofReal_mul r0]
  have h := strew_mean (G := G) (Q := Q) (τ := τ) (H := H) le_rfl mf (flag_meas F) hm (N * H) (s0, z, z, H)
  dsimp only at h
  rw [starts_eq hH] at h
  have mX : Measurable fun W => strew G τ H Q (flag F θ β) le_rfl f (N * H) (W, (s0, z, z, H)) :=
    (strew_meas (flag_meas F) le_rfl mf _).comp (f := fun W => (W, (s0, z, z, H))) (measurable_id.prodMk measurable_const)
  have top : (N : ℝ≥0∞) * ENNReal.ofReal b ≠ ∞ := ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top
  refine ⟨integrable_toReal_of_lintegral_ne_top mX.aemeasurable (ne_top_of_le_ne_top top h), ?_⟩
  unfold crowd
  rw [integral_toReal mX.aemeasurable (Filter.Eventually.of_forall fun W =>
    (ne_top_of_le_ne_top (ENNReal.natCast_ne_top _) (strew_flag F W _ _)).lt_top)]
  refine (ENNReal.toReal_mono top h).trans (le_of_eq ?_)
  rw [ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_ofReal b0]

/-- **In any one world** flags are rare as well, once `β` exceeds the distance of the prior and what there is to learn. -/
lemma strew_soft (hq : 0 < q) (hc : 0 < c) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) (n : ℕ) (p : Full S (Bel k m Λ)) :
    strew G τ H Q (flag F 1 β) le_rfl f n (W, p) ≤
      starts H n p.2.2.2 * ENNReal.ofReal (rare q c 1 β * (soft F 1 W p.2.1 * Real.exp (room G.v L n p.2.1.1.1.1 / 2))) := by
  have r0 : 0 ≤ rare q c 1 β := by unfold rare; positivity
  induction n generalizing p with
  | zero => simp [strew]
  | succ n ih =>
    have w0 := width_nonneg G p.2.1 p.1 (f p)
    have hv := G.v_pos
    have g1 : 0 < 1 + width G p.2.1 p.1 (f p) / G.v := by positivity
    have s1 := one_le_soft F zero_le_one W p.2.1
    have rs := room_step (φ := G.φ p.1 (f p)) hv (hL p.1 (f p)) p.2.1.1.1.2 n
    set R := room G.v L n (Belief.stepP G.v (G.φ p.1 (f p)) p.2.1.1.1.1) with hR
    set X := rare q c 1 β * (soft F 1 W p.2.1 * Real.exp (room G.v L (n + 1) p.2.1.1.1.1 / 2)) with hX
    rw [strew, starts]; push_cast; rw [add_mul]
    refine add_le_add ?_ ?_
    · split_ifs
      · rw [one_mul]
        refine ENNReal.ofReal_le_ofReal ((flag_le F one_pos hq hc W p.2.1).trans (mul_le_mul_of_nonneg_left ?_ r0))
        exact le_mul_of_one_le_right (by linarith) (Real.one_le_exp (div_nonneg (room_nonneg hv hL0 p.2.1.1.1.2 (n + 1)) two_pos.le))
      · exact zero_le
    · refine (lintegral_mono fun y => ih _).trans ?_
      simp only [next_clock, next_live]
      have e : ∀ y, ENNReal.ofReal (rare q c 1 β * (soft F 1 W ((notebook G Q).upd p.2.1 p.1 (f p) y) *
          Real.exp (room G.v L n ((notebook G Q).upd p.2.1 p.1 (f p) y).1.1.1 / 2)))
          = ENNReal.ofReal (rare q c 1 β * Real.exp (R / 2)) * ENNReal.ofReal (soft F 1 W ((notebook G Q).upd p.2.1 p.1 (f p) y)) := fun y => by
        have er : room G.v L n ((notebook G Q).upd p.2.1 p.1 (f p) y).1.1.1 = R := rfl
        rw [er]
        generalize soft F 1 W ((notebook G Q).upd p.2.1 p.1 (f p) y) = t
        rw [← ENNReal.ofReal_mul (mul_nonneg r0 (Real.exp_pos _).le)]
        exact congrArg _ (by ring)
      simp only [e]
      rw [lintegral_const_mul' _ _ (ENNReal.natCast_ne_top _), lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
      have sw := soft_write (G := G) (Q := Q) F le_rfl W p.2.1 p.1 (f p)
      rw [world, Kernel.comap_apply] at sw
      rw [sw]
      have e2 : √(1 + width G p.2.1 p.1 (f p) / G.v) = Real.exp (Real.log (1 + width G p.2.1 p.1 (f p) / G.v) / 2) := by
        rw [Real.sqrt_eq_rpow, Real.rpow_def_of_pos g1]; congr 1; ring
      have rs' : R + Real.log (1 + width G p.2.1 p.1 (f p) / G.v) ≤ room G.v L (n + 1) p.2.1.1.1.1 := rs
      have e3 : Real.exp (R / 2) * √(1 + width G p.2.1 p.1 (f p) / G.v) ≤ Real.exp (room G.v L (n + 1) p.2.1.1.1.1 / 2) := by
        rw [e2, ← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith)
      clear_value R
      rw [hX]
      generalize soft F 1 W p.2.1 = t at s1 ⊢
      generalize √(1 + width G p.2.1 p.1 (f p) / G.v) = u at e3 ⊢
      generalize Real.exp (room G.v L (n + 1) p.2.1.1.1.1 / 2) = w at e3 ⊢
      generalize rare q c 1 β = r at r0 ⊢
      rw [← ENNReal.ofReal_mul (by positivity)]
      refine mul_le_mul_right (ENNReal.ofReal_le_ofReal ?_) _
      calc r * Real.exp (R / 2) * (t * u) = r * t * (Real.exp (R / 2) * u) := by ring
        _ ≤ r * t * w := mul_le_mul_of_nonneg_left e3 (mul_nonneg r0 (by linarith))
        _ = _ := by ring

lemma crowd_world (hq : 0 < q) (hc : 0 < c) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (hH : 0 < H) (W : m → k → ℝ) (N : ℕ) (z : Bel k m Λ) :
    crowd G τ H Q F 1 β f (N * H) (s0, z, z, H) W ≤
      N * (rare q c 1 β * Real.exp ((far W z + room G.v L (N * H) z.1.1.1) / 2)) := by
  have r0 : 0 ≤ rare q c 1 β := by unfold rare; positivity
  have s1 := one_le_soft F zero_le_one W z
  have h := strew_soft (G := G) (τ := τ) (Q := Q) (f := f) (β := β) (H := H) F hq hc hL hL0 W (N * H) (s0, z, z, H)
  dsimp only at h
  rw [starts_eq hH] at h
  have := ENNReal.toReal_mono (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top) h
  rw [ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_ofReal (by positivity)] at this
  refine this.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ r0) (Nat.cast_nonneg _))
  rw [add_div, Real.exp_add]
  refine mul_le_mul_of_nonneg_right ((soft_le F zero_le_one W z fun u hu => look_le_far W z hu).trans (Real.exp_le_exp.2 (by linarith))) (Real.exp_pos _).le

end KDA

/-! ### 5. The loss in one world -/

section Loss

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C β L ℓ q c' θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

/-- What is charged for the critic's errors at a state: twice what it claims beyond its target there, plus what it may fall short by. Once the
episode's first memory is spent, only the second. -/
noncomputable def slip (ℓ β : ℝ) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) : ℝ :=
  if drop p.2.2.1 p.2.1 < ℓ then 2 * exceed (allow G β) c p.2.2.1 (p.2.2.2 - 1) p.1 + c.under p.2.2.1 else c.under p.2.2.1

lemma slip_mem (hC : 0 ≤ C) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) :
    c.under p.2.2.1 ≤ slip ℓ β c p ∧ 0 ≤ slip ℓ β c p ∧ slip ℓ β c p ≤ 3 * C := by
  have h1 := exceed_mem (x := allow G β) (c := c) hC p.2.2.1 (p.2.2.2 - 1) p.1
  have h2 := c.under_nonneg p.2.2.1
  have h3 := c.under_le p.2.2.1
  unfold slip; split_ifs <;> refine ⟨?_, ?_, ?_⟩ <;> linarith

lemma slip_meas (c : Claims τ (notebook G Q) E) : Measurable (slip ℓ β c) := by
  have h3 : MeasurableSet {p : Full S (Bel k m Λ) | drop p.2.2.1 p.2.1 < ℓ} :=
    measurableSet_lt (drop_meas.comp (f := fun p : Full S (Bel k m Λ) => (p.2.2.1, p.2.1)) (measurable_snd.snd.fst.prodMk measurable_snd.fst)) measurable_const
  have h2 : Measurable fun p : Full S (Bel k m Λ) => c.under p.2.2.1 := c.under_meas.comp measurable_snd.snd.fst
  exact charge_meas (c := c) (x := allow G β) allow_meas (D := {p : Full S (Bel k m Λ) | drop p.2.2.1 p.2.1 < ℓ}) h3

/-- The charges at the states the agent visits in the world `W`, in the mean, over `n` steps. -/
noncomputable def slips (W : m → k → ℝ) (ℓ β : ℝ) (c : Claims τ (notebook G Q) E) (f : Full S (Bel k m Λ) → A) (mf : Measurable f)
    (p : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, slip ℓ β c (after τ (notebook G Q) H p j h) ∂((real τ (world G W)).law p.1 (agent f mf p τ (notebook G Q) H) j)

lemma slips_nonneg (hC : 0 ≤ C) (W : m → k → ℝ) (c : Claims τ (notebook G Q) E) (f : Full S (Bel k m Λ) → A) (mf : Measurable f)
    (p : Full S (Bel k m Λ)) (n : ℕ) : 0 ≤ slips W ℓ β c f mf p n :=
  Finset.sum_nonneg fun _ _ => integral_nonneg fun _ => (slip_mem hC c _).2.1

variable [Finite A] [Nonempty A]

lemma slip_covers (hℓ : 0 < ℓ) (hC : 0 ≤ C) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) (c : Claims τ (notebook G Q) E) {lam : ℝ}
    (hlam : 0 ≤ lam) : Covers (allow G β) c (book hℓ hL hL0 Q W) lam (lam * C) (fun p => lam * slip ℓ β c p) where
  meas := (slip_meas c).const_mul _
  nonneg p := mul_nonneg hlam (slip_mem hC c p).2.1
  le p := by have := mul_le_mul_of_nonneg_left (slip_mem (ℓ := ℓ) (β := β) hC c p).2.2 hlam; linarith
  under p := mul_le_mul_of_nonneg_left (slip_mem hC c p).1 hlam
  err p hp := by
    refine mul_le_mul_of_nonneg_left (le_of_eq ?_) hlam
    have : drop p.2.2.1 p.2.1 < ℓ := hp
    unfold slip; rw [ite_eq_left this]

lemma ret_nonneg (W : m → k → ℝ) {f : Full S (Bel k m Λ) → A} (mf : Measurable f) (hC : 0 ≤ C) (p : Full S (Bel k m Λ)) (n : ℕ) :
    0 ≤ (real τ (world G W)).ret p.1 (agent f mf p τ (notebook G Q) H) Prod.fst 1 n := by
  have u1 : ∀ x : Full S (Bel k m Λ), 0 ≤ (fun _ : Full S (Bel k m Λ) => (0 : ℝ)) x ∧ (fun _ : Full S (Bel k m Λ) => (0 : ℝ)) x ≤ 3 * C := fun _ => ⟨le_rfl, by positivity⟩
  have h := run_eq (τ := τ) (M := notebook G Q) (H := H) (T := world G W) (u := fun _ => 0) (C := C) measurable_const u1 mf hC p n
  have h2 := ((run_mem (τ := τ) (M := notebook G Q) (H := H) (u := fun _ => 0) (C := C) measurable_const u1 mf (world G W) hC n).2 p).1
  rw [h] at h2
  simpa using h2

/-- What the charges are, once every episode is known to earn `v` up to them. -/
lemma fund_loss (F : Fan m q c') (hC : 0 < C) (hℓ : 0 < ℓ) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E)
    {f : Full S (Bel k m Λ) → A} (mf : Measurable f) (z : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) {lam v K : ℝ} (hlam : 0 ≤ lam)
    (h : Funds H s0 (fun p => lam * slip ℓ β c p) (book hℓ hL hL0 Q W) (counted (β := β) (θ := θ) (τ := τ) (H := H) F mf W) C K v N) :
    N * v - (real τ (world G W)).ret s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) Prod.fst 1 (N * H) ≤
      C * crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W + K * room G.v L (N * H) z.1.1.1 + lam * slips W ℓ β c f mf (s0, z, z, H) (N * H) := by
  have h := h (s0, z, z, H) ⟨rfl, rfl, rfl⟩
  unfold fund at h
  have cv := slip_covers (β := β) hℓ hC.le hL hL0 W c hlam
  rw [run_eq (C := lam * C) cv.meas (fun p => ⟨cv.nonneg p, cv.le p⟩) mf (mul_nonneg hlam hC.le) (s0, z, z, H)] at h
  have e : ∑ j ∈ Finset.range (N * H), ∫ h, lam * slip ℓ β c (after τ (notebook G Q) H (s0, z, z, H) j h)
      ∂((real τ (world G W)).law s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) j) = lam * slips W ℓ β c f mf (s0, z, z, H) (N * H) := by
    unfold slips; rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => integral_const_mul _ _
  dsimp only at h
  rw [e] at h
  change _ ≤ _ + C * crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W + _ * room G.v L (N * H) z.1.1.1 at h
  linarith

/-- **The loss in one world, for any split.** `v` as in `funds`. -/
theorem split_loss (F : Fan m q c') (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c') (hβ : 0 ≤ β) (hC : 0 < C) (hℓ : 0 < ℓ) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hr : Raises (allow G β) c) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c f) (z : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) {η lam v : ℝ} (hη : 0 < η) (hηC : η * C ≤ 1) (hlam : 0 ≤ lam)
    (hv : v ≤ Frozen.best τ (world G W) H s0)
    (hmix : ∀ g : ℕ → S → A, (∀ h, Measurable (g h)) → ∃ μ, 0 ≤ μ ∧ μ ≤ lam ∧
      v ≤ μ * (Frozen.best τ (world G W) H s0 - worth τ (world G W) g H s0 - η * C ^ 2 / 4) + worth τ (world G W) g H s0) :
    N * v - (real τ (world G W)).ret s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) Prod.fst 1 (N * H) ≤
      C * crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W
        + (lam * (34 * slack ℓ * β / η) + (lam + 1) * (C / ℓ)) * room G.v L (N * H) z.1.1.1
        + lam * slips W ℓ β c f mf (s0, z, z, H) (N * H) := by
  have cl : 0 ≤ C / ℓ := by positivity
  have s0' := slack_nonneg hℓ
  have hK : 0 ≤ lam * (34 * slack ℓ * β / η) + (lam + 1) * (C / ℓ) := by positivity
  exact fund_loss F hC hℓ hL0 hL c mf z N W hlam (funds (H := H) (counted F mf W) (slip_covers (β := β) hℓ hC.le hL hL0 W c hlam) mf hf hC
    (mul_nonneg hlam hC.le) hK hℓ hη hηC (fun z s a => allow_nonneg hβ z s a) (k := 2 * β * slack ℓ) (by positivity)
    (fun s a h1 h2 => allow_price hβ hℓ hL hL0 W s a h1 h2) (le_of_eq (by ring)) hH hlam hr (fun z hz => allow_near F hθ hq hc W hz) hv
    (fun z _ => hmix (c.act z) fun h => (c.act_meas h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)) N)

/-- **The loss where there is a gap** does not grow with the number of episodes, but for what `β` and `room` take from it. From the first action that is
not best, the episode loses at least `Δ` in the mean, and a bend that costs a third of that is paid for by the loss itself. -/
theorem gap_loss (F : Fan m q c') (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c') (hβ : 0 ≤ β) (hC : 0 < C) (hℓ : 0 < ℓ) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hr : Raises (allow G β) c) {f : Full S (Bel k m Λ) → A} (mf : Measurable f)
    (hf : Sticks ℓ c f) (z : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) {Δ : ℝ} (hΔ : 0 < Δ) (hΔC : Δ ≤ C) (hgap : Gap E (world G W) Δ) :
    N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) Prod.fst 1 (N * H) ≤
      C * crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W
        + (136 / 3 * slack ℓ * β * C ^ 2 / Δ + 7 / 3 * (C / ℓ)) * room G.v L (N * H) z.1.1.1
        + 4 / 3 * slips W ℓ β c f mf (s0, z, z, H) (N * H) := by
  have cl : 0 ≤ C / ℓ := by positivity
  have s0' := slack_nonneg hℓ
  have lam0 : (0 : ℝ) ≤ 4 / 3 := by norm_num
  refine fund_loss F hC hℓ hL0 hL c mf z N W lam0 (seek_funds (H := H) (η := Δ / C ^ 2) (Δ := Δ) (counted F mf W)
    (slip_covers (β := β) hℓ hC.le hL hL0 W c lam0) mf hf hC (mul_nonneg lam0 hC.le) (by positivity) hℓ (by positivity)
    (by rw [div_mul_eq_mul_div, div_le_one (by positivity)]; nlinarith) (fun z s a => allow_nonneg hβ z s a) (k := 2 * β * slack ℓ) (by positivity)
    (fun s a h1 h2 => allow_price hβ hℓ hL hL0 W s a h1 h2) (le_of_eq (by field_simp; ring)) hH le_rfl hr (fun z hz => allow_near F hθ hq hc W hz)
    hgap (le_of_eq (by field_simp)) N)

lemma mid {t : ℝ} (h1 : 1 / 2 ≤ t) (h2 : t ≤ 2) : t ^ 2 + 1 ≤ 5 / 2 * t := by nlinarith

/-- **The loss in every world**, gap or not. -/
theorem any_loss (F : Fan m q c') (hθ : 0 < θ) (hq : 0 < q) (hc : 0 < c') {J : ℝ} (hβ : 0 < β) (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ) (hH : 0 < H)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hr : Raises (allow G β) c)
    {f : Full S (Bel k m Λ) → A} (mf : Measurable f) (hf : Sticks ℓ c f) (z : Bel k m Λ) {N : ℕ} (hN : 0 < N) (hroom : room G.v L (N * H) z.1.1.1 ≤ J)
    (W : m → k → ℝ) :
    N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) Prod.fst 1 (N * H) ≤
      C * (crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W + 7.3 * √(slack ℓ * β * (N * J)) + 2 * J / ℓ) + slips W ℓ β c f mf (s0, z, z, H) (N * H) := by
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have s0' := slack_pos hℓ
  have bC := (best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start)
  have b0 := ((best_mem (τ := τ) (T := world G W) H).2 s0).1
  have cr0 : 0 ≤ crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W := ENNReal.toReal_nonneg
  have sl0 := slips_nonneg (ℓ := ℓ) (β := β) hC.le W c f mf (s0, z, z, H) (N * H)
  set X := 136 * slack ℓ * β * J with hX
  have X0 : 0 < X := by positivity
  set y := √(N * X) with hy
  have y0 : 0 < y := Real.sqrt_pos.2 (by positivity)
  have y2 : y ^ 2 = N * X := Real.sq_sqrt (by positivity)
  have yle : 5 / 8 * y ≤ 7.3 * √(slack ℓ * β * (N * J)) := by
    have e : y = √136 * √(slack ℓ * β * (N * J)) := by rw [hy, ← Real.sqrt_mul (by norm_num)]; congr 1; rw [hX]; ring
    have : √136 ≤ 11.67 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
    rw [e]
    nlinarith [Real.sqrt_nonneg (slack ℓ * β * (N * J))]
  have r0 := ret_nonneg (G := G) (τ := τ) (H := H) (Q := Q) W mf hC.le (s0, z, z, H) (N * H)
  dsimp only at r0
  have J2 : 0 ≤ 2 * J / ℓ := by positivity
  -- with a bend of `η`
  have go : ∀ η : ℝ, 0 < η → η * C ≤ 1 → N * Frozen.best τ (world G W) H s0
      - (real τ (world G W)).ret s0 (agent f mf (s0, z, z, H) τ (notebook G Q) H) Prod.fst 1 (N * H) ≤
      C * crowd G τ H Q F θ β f (N * H) (s0, z, z, H) W + (N * (η * C ^ 2 / 4) + X / (4 * η)) + C * (2 * J / ℓ)
        + slips W ℓ β c f mf (s0, z, z, H) (N * H) := fun η hη hηC => by
    have h := split_loss F hθ hq hc hβ.le hC hℓ hH hL0 hL c hr mf hf z N W (η := η) (lam := 1) (v := Frozen.best τ (world G W) H s0 - η * C ^ 2 / 4)
      hη hηC (by norm_num) (by have : 0 ≤ η * C ^ 2 / 4 := by positivity
                               linarith) fun g hg => ⟨1, by norm_num, le_rfl, by linarith⟩
    have k0 : 0 ≤ 1 * (34 * slack ℓ * β / η) + (1 + 1) * (C / ℓ) := by positivity
    have h2 := mul_le_mul_of_nonneg_left hroom k0
    have e : (1 * (34 * slack ℓ * β / η) + (1 + 1) * (C / ℓ)) * J = X / (4 * η) + C * (2 * J / ℓ) := by rw [hX]; field_simp; ring
    linarith
  rcases le_or_gt X N with h1 | h1
  · -- the best bend
    have yN : y ≤ N := by
      rw [hy]; refine Real.sqrt_le_iff.2 ⟨n0.le, ?_⟩; nlinarith
    have h := go (y / N / C) (by positivity) (by rw [div_mul_cancel₀ _ hC.ne']; exact (div_le_one n0).2 yN)
    have e : N * (y / N / C * C ^ 2 / 4) + X / (4 * (y / N / C)) = C * (y / 2) := by
      have : X = y ^ 2 / N := by rw [y2]; field_simp
      rw [this]; field_simp; ring
    rw [e] at h
    have : C * (y / 2) ≤ C * (7.3 * √(slack ℓ * β * (N * J))) := mul_le_mul_of_nonneg_left (by linarith) hC.le
    linarith
  rcases le_or_gt X (4 * N) with h2 | h2
  · -- the largest bend
    have h := go (1 / C) (by positivity) (by rw [one_div, inv_mul_cancel₀ hC.ne'])
    have e : N * (1 / C * C ^ 2 / 4) + X / (4 * (1 / C)) = C * ((N + X) / 4) := by field_simp
    rw [e] at h
    have k : (N + X) / 4 ≤ 5 / 8 * y := by
      have t1 : (N : ℝ) ≤ y := by rw [hy]; exact Real.le_sqrt_of_sq_le (by nlinarith)
      have t2 : y ≤ 2 * N := Real.sqrt_le_iff.2 ⟨by positivity, by nlinarith⟩
      have t3 := mid (t := y / N) (by rw [le_div_iff₀ n0]; linarith) (by rw [div_le_iff₀ n0]; linarith)
      have t4 : (y / N) ^ 2 = X / N := by rw [div_pow, y2]; field_simp
      rw [t4] at t3
      have t5 := mul_le_mul_of_nonneg_right t3 n0.le
      have t6 : (X / N + 1) * N = X + N := by field_simp
      have t7 : 5 / 2 * (y / N) * N = 5 / 2 * y := by field_simp
      rw [t6, t7] at t5; linarith
    have := mul_le_mul_of_nonneg_left (k.trans yle) hC.le
    linarith
  · -- too few episodes for any claim
    have t1 : 2 * (N : ℝ) ≤ y := by rw [hy]; exact Real.le_sqrt_of_sq_le (by nlinarith)
    have t2 : (N : ℝ) * Frozen.best τ (world G W) H s0 ≤ C * N := by rw [mul_comm]; exact mul_le_mul_of_nonneg_right bC n0.le
    have t3 := mul_le_mul_of_nonneg_left (show (N : ℝ) ≤ 7.3 * √(slack ℓ * β * (N * J)) by linarith) hC.le
    have t4 := mul_nonneg hC.le cr0
    have t5 := mul_nonneg hC.le J2
    linarith

end Loss

/-! ### 6. Gaps that are seldom small -/

section Cake

/-- If small gaps are rare in proportion to their size, one over the gap, cut off at `M`, is a logarithm of `M` in the mean. -/
lemma cake {X : Type*} [MeasurableSpace X] {ν : Measure X} [IsProbabilityMeasure ν] {Δ : X → ℝ} (mΔ : Measurable Δ) (Δ0 : ∀ w, 0 < Δ w) {K a M : ℝ}
    (hK : 0 < K) (ha : 0 < a) (hM : 0 < M) (h : ∀ ε > 0, ν.real {w | Δ w ≤ ε} ≤ K * ε) :
    Integrable (fun w => min M (a / Δ w)) ν ∧ ∫ w, min M (a / Δ w) ∂ν ≤ K * a * (1 + Real.log (1 + M / (K * a))) := by
  set f : X → ℝ := fun w => min M (a / Δ w) with hf
  have mf : Measurable f := measurable_const.min (measurable_const.div mΔ)
  have f0 : ∀ w, 0 ≤ f w := fun w => le_min hM.le (div_pos ha (Δ0 w)).le
  have f1 : ∀ w, f w ≤ M := fun w => min_le_left _ _
  have fi : Integrable f ν := bdd_int mf (B := M) fun w => by rw [abs_of_nonneg (f0 w)]; exact f1 w
  refine ⟨fi, ?_⟩
  set b := K * a with hb
  have b0 : 0 < b := mul_pos hK ha
  have l0 : 0 ≤ Real.log (1 + M / b) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
  rcases le_or_gt M b with h1 | h1
  · have := (mean_mem' (μ := ν) mf f0 f1).2
    nlinarith [mul_nonneg b0.le l0]
  have key : ∫⁻ w, ENNReal.ofReal (f w) ∂ν ≤ ENNReal.ofReal (b + b * Real.log (M / b)) := by
    rw [lintegral_eq_lintegral_meas_lt ν (Filter.Eventually.of_forall f0) mf.aemeasurable]
    have un : Set.Ioi (0 : ℝ) = Set.Ioc 0 b ∪ (Set.Ioc b M ∪ Set.Ioi M) := by
      rw [Set.Ioc_union_Ioi_eq_Ioi h1.le, Set.Ioc_union_Ioi_eq_Ioi b0.le]
    rw [un]
    refine (lintegral_union_le _ _ _).trans ?_
    rw [ENNReal.ofReal_add b0.le (mul_nonneg b0.le (Real.log_nonneg ((one_le_div b0).2 h1.le)))]
    refine add_le_add ?_ ((lintegral_union_le _ _ _).trans ?_)
    · refine (lintegral_mono fun t => prob_le_one).trans ?_
      simp
    · have z : ∫⁻ t in Set.Ioi M, ν {w | t < f w} = 0 := by
        rw [setLIntegral_congr_fun measurableSet_Ioi (g := fun _ => 0) fun t ht => ?_]
        · simp
        · have : {w | t < f w} = ∅ := Set.eq_empty_of_forall_notMem fun w hw => absurd (f1 w) (not_le.2 (lt_trans ht hw))
          simp only [this, measure_empty]
      rw [z, add_zero]
      have bd : ∫⁻ t in Set.Ioc b M, ν {w | t < f w} ≤ ∫⁻ t in Set.Ioc b M, ENNReal.ofReal (b * t⁻¹) := by
        refine setLIntegral_mono' measurableSet_Ioc fun t ht => ?_
        have t0 : 0 < t := b0.trans ht.1
        have sub : {w | t < f w} ⊆ {w | Δ w ≤ a / t} := fun w hw => by
          have : t < a / Δ w := lt_of_lt_of_le hw (min_le_right _ _)
          rw [lt_div_iff₀ (Δ0 w)] at this
          change Δ w ≤ a / t
          rw [le_div_iff₀ t0]; linarith
        refine (measure_mono sub).trans ?_
        have := h (a / t) (by positivity)
        rw [measureReal_def] at this
        have e : b * t⁻¹ = K * (a / t) := by rw [hb]; ring
        rw [e]; exact ENNReal.le_ofReal_iff_toReal_le (measure_ne_top _ _) (by positivity) |>.2 this
      refine bd.trans (le_of_eq ?_)
      have ii : IntervalIntegrable (fun t : ℝ => b * t⁻¹) volume b M := by
        refine (intervalIntegral.intervalIntegrable_inv (fun t ht => ?_) continuousOn_id).const_mul b
        rw [Set.uIcc_of_le h1.le] at ht; exact (b0.trans_le ht.1).ne'
      rw [← ofReal_integral_eq_lintegral_ofReal ((intervalIntegrable_iff_integrableOn_Ioc_of_le h1.le).1 ii)
        ((ae_restrict_iff' measurableSet_Ioc).2 (Filter.Eventually.of_forall fun t ht => mul_nonneg b0.le (inv_nonneg.2 (b0.trans ht.1).le))),
        ← intervalIntegral.integral_of_le h1.le, intervalIntegral.integral_const_mul, integral_inv_of_pos b0 hM]
  have lb : Real.log (M / b) ≤ Real.log (1 + M / b) := Real.log_le_log (by positivity) (by linarith)
  have l1 : 0 ≤ Real.log (M / b) := Real.log_nonneg ((one_le_div b0).2 h1.le)
  rw [integral_eq_lintegral_of_nonneg_ae (Filter.Eventually.of_forall f0) mf.aestronglyMeasurable]
  refine (ENNReal.toReal_mono ENNReal.ofReal_ne_top key).trans ?_
  rw [ENNReal.toReal_ofReal (by positivity)]
  nlinarith [mul_le_mul_of_nonneg_left lb b0.le]

end Cake

/-! ### 7. The rule that refreezes, and its two rates -/

section Rates

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C β L ℓ q c' θ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

/-- A critic for the rule is a critic for the memory without a bonus. -/
def bare (c : Claims τ (notebook G Q) E) (hr : Raises (allow G β) c) : Critic τ (notebook G Q) E :=
  { c with
    low := fun z {h s} a hs => by
      refine le_trans (min_le_min_left _ ?_) (hr z a hs)
      have : (notebook G Q).bonus z s a = 0 := by change 0 / (2 * G.v) * width G z s a = 0; rw [zero_div, zero_mul]
      unfold target aim
      rw [this]
      exact add_le_add_right (Real.sqrt_nonneg _) _ }

lemma raises_lift (r : ℝ) (c : Claims τ (notebook G Q) E) (hr : Raises (allow G β) c) :
    Raises (allow G β) (lift r (bare c hr)).toClaims := fun z _ _ a hs => hr (strip z) a hs

/-- The charges for the critic's errors at the states where the refreezing rule goes in the world `W`, in the mean, over `n` steps. -/
noncomputable def lapse (W : m → k → ℝ) (ℓ r β : ℝ) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, slip ℓ β c (after τ (notebook G Q) H p j h) ∂((real τ (world G W)).law p.1 (refreeze r c p) j)

lemma slips_eq (W : m → k → ℝ) (r : ℝ) (c : Claims τ (notebook G Q) E) (hr : Raises (allow G β) c) (z0 : Bel k m Λ) (n : ℕ) :
    slips W ℓ β (lift r (bare c hr)).toClaims (reader r (bare c hr)) (reader_meas r (bare c hr)) (s0, pad H z0, pad H z0, H) n =
      lapse W ℓ r β c (s0, z0, z0, H) n := by
  unfold slips lapse
  refine Finset.sum_congr rfl fun j _ => ?_
  have e := refreeze_eq (s0 := s0) r (bare c hr) z0
  change refreeze r c (s0, z0, z0, H) = _ at e
  rw [e]
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  obtain ⟨-, -, -, -, h5⟩ := same_life (s0 := s0) (τ := τ) (H := H) (G := G) (Q := Q) (hκ := le_rfl) r z0 j h
  dsimp only at h5 ⊢
  rw [h5]; rfl

lemma lapse_nonneg (hC : 0 ≤ C) (W : m → k → ℝ) (r : ℝ) (c : Claims τ (notebook G Q) E) (p : Full S (Bel k m Λ)) (n : ℕ) : 0 ≤ lapse W ℓ r β c p n :=
  Finset.sum_nonneg fun _ _ => integral_nonneg fun _ => (slip_mem hC c _).2.1

variable [Finite A] [Nonempty A]

lemma few {N : ℕ} (hN : 0 < N) (hc : 0 < c') {x : ℝ} (h : 2 * Real.log N + x + 2 * Real.log (1 / c') ≤ θ * q * β) :
    N * (rare q c' θ β * Real.exp (x / 2)) ≤ 1 := by
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have e : N * (rare q c' θ β * Real.exp (x / 2)) = Real.exp (Real.log N + x / 2 + Real.log (1 / c') - θ * q * β / 2) := by
    rw [Real.exp_sub, Real.exp_add, Real.exp_add, Real.exp_log n0, Real.exp_log (by positivity), rare]; field_simp
  rw [e, Real.exp_le_one_iff]; linarith

/-- **The rate in every world.** With `β` above the distance of the prior from the world, what there is to learn and `2 log N`, the loss is of
order `√N`, whether or not the world has a gap. -/
theorem rate_every (F : Fan m q c') (hq : 0 < q) (hc : 0 < c') {J r : ℝ} (hβ : 0 < β) (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ) (hr : ℓ ≤ r) (hH : 0 < H)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hc' : Raises (allow G β) c) (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (W : m → k → ℝ) (hW : 2 * Real.log N + (far W z0 + J) + 2 * Real.log (1 / c') ≤ q * β) :
    N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (7.3 * √(slack ℓ * β * (N * J)) + 2 * J / ℓ + 1) + lapse W ℓ r β c (s0, z0, z0, H) (N * H) := by
  have h := any_loss (H := H) F one_pos hq hc hβ hJ hC hℓ hH hL0 hL (lift r (bare c hc')).toClaims (raises_lift r c hc')
    (reader_meas r (bare c hc')) (reader_sticks hr (bare c hc')) (pad H z0) hN hroom W
  rw [slips_eq] at h
  have e := refreeze_eq (s0 := s0) r (bare c hc') z0
  change refreeze r c (s0, z0, z0, H) = _ at e
  rw [e]
  have cw := crowd_world (G := G) (τ := τ) (Q := diary G Q 0 le_rfl H r) (f := reader r (bare c hc')) (β := β) (s0 := s0) F hq hc hL hL0 hH W N (pad H z0)
  have e2 : far W (pad H z0) = far W z0 := rfl
  have e3 : (pad H z0).1.1.1 = z0.1.1.1 := rfl
  rw [e2, e3] at cw
  have f1 := few (θ := 1) (q := q) (β := β) hN hc (x := far W z0 + room G.v L (N * H) z0.1.1.1) (by linarith)
  have := mul_le_mul_of_nonneg_left (cw.trans f1) hC.le
  linarith

/-- **The rate in a world with a gap**, for the same `β`: a power of `log N`. -/
theorem rate_gap (F : Fan m q c') (hq : 0 < q) (hc : 0 < c') {J r Δ : ℝ} (hβ : 0 < β) (hC : 0 < C) (hℓ : 0 < ℓ) (hr : ℓ ≤ r) (hH : 0 < H)
    (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hc' : Raises (allow G β) c) (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (W : m → k → ℝ) (hW : 2 * Real.log N + (far W z0 + J) + 2 * Real.log (1 / c') ≤ q * β)
    (hΔ : 0 < Δ) (hΔC : Δ ≤ C) (hgap : Gap E (world G W) Δ) :
    N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (1 + 7 / 3 * (J / ℓ)) + 136 / 3 * slack ℓ * β * C ^ 2 * J / Δ + 4 / 3 * lapse W ℓ r β c (s0, z0, z0, H) (N * H) := by
  have h := gap_loss (H := H) F one_pos hq hc hβ.le hC hℓ hH hL0 hL (lift r (bare c hc')).toClaims (raises_lift r c hc')
    (reader_meas r (bare c hc')) (reader_sticks hr (bare c hc')) (pad H z0) N W hΔ hΔC hgap
  rw [slips_eq] at h
  have e := refreeze_eq (s0 := s0) r (bare c hc') z0
  change refreeze r c (s0, z0, z0, H) = _ at e
  rw [e]
  have cw := crowd_world (G := G) (τ := τ) (Q := diary G Q 0 le_rfl H r) (f := reader r (bare c hc')) (β := β) (s0 := s0) F hq hc hL hL0 hH W N (pad H z0)
  have e2 : far W (pad H z0) = far W z0 := rfl
  have e3 : (pad H z0).1.1.1 = z0.1.1.1 := rfl
  rw [e2, e3] at cw
  rw [e3] at h
  have f1 := few (θ := 1) (q := q) (β := β) hN hc (x := far W z0 + room G.v L (N * H) z0.1.1.1) (by linarith)
  have h1 := mul_le_mul_of_nonneg_left (cw.trans f1) hC.le
  have s0' := slack_pos hℓ
  have p0 : 0 ≤ 136 / 3 * slack ℓ * β * C ^ 2 / Δ + 7 / 3 * (C / ℓ) := by positivity
  have h2 := mul_le_mul_of_nonneg_left hroom p0
  have e4 : (136 / 3 * slack ℓ * β * C ^ 2 / Δ + 7 / 3 * (C / ℓ)) * J + C * 1 =
      C * (1 + 7 / 3 * (J / ℓ)) + 136 / 3 * slack ℓ * β * C ^ 2 * J / Δ := by ring
  linarith

/-- **The rate for a fixed prior.** Let every world have a gap `Δ W`, and let gaps below `ε` have prior chance at most `K ε`. Then the mean loss is
of order `β J log N`: with `β` about `2 log N` and `J` about `d log N`, that is `d K C² log³ N`. `D` is anything below the loss, less critic errors. -/
theorem rate_prior (F : Fan m q c') (hθ : 0 < θ) (h1 : θ < 1) (hq : 0 < q) (hc : 0 < c') {J r K : ℝ} (hβ : 0 < β) (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ)
    (hr : ℓ ≤ r) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hc' : Raises (allow G β) c)
    (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (hβN : 2 * Real.log N + Fintype.card k * Real.log (1 / (1 - θ)) + 2 * Real.log (1 / c') ≤ θ * q * β)
    {Δ : (m → k → ℝ) → ℝ} (mΔ : Measurable Δ) (hΔ : ∀ W, 0 < Δ W) (hΔC : ∀ W, Δ W ≤ C) (hgap : ∀ W, Gap E (world G W) (Δ W)) (hK : 0 < K)
    (hrare : ∀ ε > 0, (drawn G z0 s0).real {W | Δ W ≤ ε} ≤ K * ε)
    {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ N * Frozen.best τ (world G W) H s0 - (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H)
      - 4 / 3 * lapse W ℓ r β c (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ C * (1 + 7 / 3 * (J / ℓ))
      + K * (136 / 3 * slack ℓ * β * C ^ 2 * J) * (1 + Real.log (1 + N * C / (K * (136 / 3 * slack ℓ * β * C ^ 2 * J)))) := by
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have sp := slack_pos hℓ
  set a := 136 / 3 * slack ℓ * β * C ^ 2 * J with ha
  have a0 : 0 < a := by positivity
  set X := crowd G τ H (diary G Q 0 le_rfl H r) F θ β (reader r (bare c hc')) (N * H) (s0, pad H z0, pad H z0, H) with hX
  obtain ⟨iX, mX⟩ := crowd_mean (G := G) (τ := τ) (Q := diary G Q 0 le_rfl H r) (β := β) (s0 := s0) F (reader_meas r (bare c hc')) hθ h1 hq hc hH N (pad H z0)
  have ed : drawn G (pad H z0) s0 = drawn G z0 s0 := rfl
  rw [ed, ← hX] at iX mX
  have mX1 : ∫ W, X W ∂(drawn G z0 s0) ≤ 1 := by
    refine mX.trans ?_
    have g0 : 0 < 1 - θ := sub_pos.2 h1
    have e : (√(1 - θ))⁻¹ ^ Fintype.card k = Real.exp (Fintype.card k * Real.log (1 / (1 - θ)) / 2) := by
      have : (√(1 - θ))⁻¹ = Real.exp (Real.log (1 / (1 - θ)) / 2) := by
        rw [one_div, Real.log_inv, neg_div, Real.exp_neg, Real.sqrt_eq_rpow, Real.rpow_def_of_pos g0]; congr 2; ring
      rw [this, ← Real.exp_natCast_mul]; congr 1; ring
    rw [e]
    exact few hN hc hβN
  obtain ⟨iM, hM⟩ := cake (ν := drawn G z0 s0) mΔ hΔ hK a0 (M := N * C) (by positivity) hrare
  have pt : ∀ W, D W ≤ C * X W + 7 / 3 * (C / ℓ) * J + min (N * C) (a / Δ W) := fun W => by
    have hd := hDle W
    have h := gap_loss (H := H) F hθ hq hc hβ.le hC hℓ hH hL0 hL (lift r (bare c hc')).toClaims (raises_lift r c hc')
      (reader_meas r (bare c hc')) (reader_sticks hr (bare c hc')) (pad H z0) N W (hΔ W) (hΔC W) (hgap W)
    rw [slips_eq] at h
    have e := refreeze_eq (s0 := s0) r (bare c hc') z0
    change refreeze r c (s0, z0, z0, H) = _ at e
    have r0 := ret_nonneg (G := G) (τ := τ) (H := H) (Q := diary G Q 0 le_rfl H r) W (reader_meas r (bare c hc')) hC.le (s0, pad H z0, pad H z0, H) (N * H)
    dsimp only at r0
    rw [← e] at h r0
    have x0 : 0 ≤ X W := ENNReal.toReal_nonneg
    have l0 := lapse_nonneg (ℓ := ℓ) (β := β) hC.le W r c (s0, z0, z0, H) (N * H)
    have bC := (best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start)
    have cl : 0 ≤ 7 / 3 * (C / ℓ) * J := by positivity
    have k1 : D W ≤ N * C := by have := mul_le_mul_of_nonneg_left bC n0.le; linarith
    have e3 : (pad H z0).1.1.1 = z0.1.1.1 := rfl
    rw [e3] at h
    have p0 : 0 ≤ 136 / 3 * slack ℓ * β * C ^ 2 / Δ W + 7 / 3 * (C / ℓ) := by have := hΔ W; positivity
    have h2 := mul_le_mul_of_nonneg_left hroom p0
    have e4 : (136 / 3 * slack ℓ * β * C ^ 2 / Δ W + 7 / 3 * (C / ℓ)) * J = a / Δ W + 7 / 3 * (C / ℓ) * J := by rw [ha]; ring
    have k2 : D W ≤ C * X W + 7 / 3 * (C / ℓ) * J + a / Δ W := by linarith
    have := mul_nonneg hC.le x0
    rcases min_choice (N * C) (a / Δ W) with h | h <;> rw [h] <;> linarith
  have i1 : Integrable (fun W => C * X W + 7 / 3 * (C / ℓ) * J) (drawn G z0 s0) := (iX.const_mul C).add (integrable_const _)
  have := integral_mono hD (i1.add iM) pt
  rw [integral_add' i1 iM, integral_add (iX.const_mul C) (integrable_const _), integral_const_mul, integral_const, probReal_univ, one_smul] at this
  have := mul_le_mul_of_nonneg_left mX1 hC.le
  have e : C * (1 + 7 / 3 * (J / ℓ)) = C * 1 + 7 / 3 * (C / ℓ) * J := by ring
  rw [e]; linarith

variable [MeasurableSingletonClass A]

/-- **Hence the gap to the Bayes optimum.** No policy, whatever it computes from the prior and the past, earns more than that above the rule in the mean over
the prior, if the critic is exact. -/
theorem rate_bayes (F : Fan m q c') (hθ : 0 < θ) (h1 : θ < 1) (hq : 0 < q) (hc : 0 < c') {J r K : ℝ} (hβ : 0 < β) (hJ : 0 < J) (hC : 0 < C) (hℓ : 0 < ℓ)
    (hr : ℓ ≤ r) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (c : Claims τ (notebook G Q) E) (hc' : Raises (allow G β) c)
    (hex : ∀ z h s, exceed (allow G β) c z h s = 0) (hun : ∀ z, c.under z = 0)
    (z0 : Bel k m Λ) {N : ℕ} (hN : 0 < N) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (hβN : 2 * Real.log N + Fintype.card k * Real.log (1 / (1 - θ)) + 2 * Real.log (1 / c') ≤ θ * q * β)
    {Δ : (m → k → ℝ) → ℝ} (mΔ : Measurable Δ) (hΔ : ∀ W, 0 < Δ W) (hΔC : ∀ W, Δ W ≤ C) (hgap : ∀ W, Gap E (world G W) (Δ W)) (hK : 0 < K)
    (hrare : ∀ ε > 0, (drawn G z0 s0).real {W | Δ W ≤ ε} ≤ K * ε) (hmove : ∀ s a y, τ.move s a y = G.move s a y) (π : Policy A (ℝ × (m → ℝ))) :
    ∫ W, (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) ∂(drawn G z0 s0)
      - ∫ W, (real τ (world G W)).ret s0 (refreeze r c (s0, z0, z0, H)) Prod.fst 1 (N * H) ∂(drawn G z0 s0) ≤
      C * (1 + 7 / 3 * (J / ℓ))
        + K * (136 / 3 * slack ℓ * β * C ^ 2 * J) * (1 + Real.log (1 + N * C / (K * (136 / 3 * slack ℓ * β * C ^ 2 * J)))) := by
  have i1 := (mixed_ret hmove z0 s0 π (N * H)).1
  have i2 := (mixed_ret hmove z0 s0 (refreeze r c (s0, z0, z0, H)) (N * H)).1
  rw [← integral_sub i1 i2]
  refine rate_prior F hθ h1 hq hc hβ hJ hC hℓ hr hH hL0 hL c hc' z0 hN hroom hβN mΔ hΔ hΔC hgap hK hrare (i1.sub i2) fun W => ?_
  have l0 : lapse W ℓ r β c (s0, z0, z0, H) (N * H) = 0 := by
    have h0 : ∀ p, slip ℓ β c p = 0 := fun p => by unfold slip; simp [hex, hun]
    unfold lapse
    simp [h0]
  rw [l0]
  have := ret_le_episodes (T := world G W) E N π
  linarith

end Rates

/-! ### 8. A critic without error exists -/

section Exact

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z] [Finite A] [Nonempty A]
  {τ : Task S A Y} {H : ℕ} {s0 : S} {C : ℝ}

/-- Backward induction for the frozen memory with the bonus of `aim`, clipped to what the episode can still pay. -/
noncomputable def planV (M : Memo S A Y Z) (E : Rounds τ H s0 C) (x : Z → S → A → ℝ) (z : Z) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => min (min C (E.cap (h + 1) s)) (⨆ a, (∫ y, (τ.pay s a y + planV M E x z h (τ.move s a y)) ∂(M.guess (z, (s, a)))
      + √(vari (M.guess (z, (s, a))) (fun y => τ.pay s a y + planV M E x z h (τ.move s a y)) * (Real.exp (x z s a) - 1))))

theorem exact_aim [MeasurableSingletonClass A] (M : Memo S A Y Z) (E : Rounds τ H s0 C) (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h))
    {x : Z → S → A → ℝ} (hx : Measurable fun p : Z × (S × A) => x p.1 p.2.1 p.2.2) :
    ∃ c : Claims τ M E, Raises x c ∧ (∀ z h s, exceed x c z h s = 0) ∧ ∀ z, c.under z = 0 := by
  have e1 : ∀ z h s, planV M E x z (h + 1) s = min (min C (E.cap (h + 1) s)) (⨆ a, aim τ M x (planV M E x) z h s a) := fun _ _ _ => rfl
  have hm : ∀ h, Measurable fun p : Z × S => planV M E x p.1 h p.2 := by
    intro h
    induction h with
    | zero => exact measurable_const
    | succ h ih =>
      -- `aim` at `h` looks at the values at `h` only
      let U : Z → ℕ → S → ℝ := fun z _ s => planV M E x z h s
      have t : ∀ a, Measurable fun p : Z × S => aim τ M x (planV M E x) p.1 h p.2 a := fun a =>
        (aim_meas (τ := τ) (M := M) hx U (fun _ => ih) h).comp (f := fun p : Z × S => (p.1, (p.2, a)))
          (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
      simp only [e1]
      exact Measurable.min (measurable_const.min ((hcap (h + 1)).comp measurable_snd)) (Measurable.iSup t)
  have an : ∀ z h s a, (∀ s, 0 ≤ planV M E x z h s) → 0 ≤ aim τ M x (planV M E x) z h s a := fun z h s a h0 =>
    add_nonneg (integral_nonneg fun _ => add_nonneg (τ.pay_nonneg _ _ _) (h0 _)) (Real.sqrt_nonneg _)
  have h0 : ∀ z h s, 0 ≤ planV M E x z h s := by
    intro z h
    induction h with
    | zero => intro s; exact le_rfl
    | succ h ih => intro s; rw [e1]; exact le_min (le_min hC (E.cap_nonneg _ _)) (Real.iSup_nonneg fun a => an z h s a ih)
  have tm := fun h => aim_meas (τ := τ) (M := M) hx (planV M E x) hm h
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun h (p : Z × S) a => aim τ M x (planV M E x) p.1 h p.2 a) fun h a =>
    (tm h).comp (f := fun p : Z × S => (p.1, (p.2, a))) (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  have hb : ∀ z h s, planV M E x z (h + 1) s ≤ aim τ M x (planV M E x) z h s (g h (z, s)) := fun z h s => by
    rw [e1]; exact (min_le_right _ _).trans (ciSup_le fun a => hg.le h (z, s) a)
  refine ⟨{ V := planV M E x, act := fun z h s => g h (z, s), V_meas := hm, act_meas := fun h => hg.meas h, V_zero := fun _ _ => rfl, V_nonneg := h0,
            V_le := fun z h s => ?_, V_cap := fun z {h s} _ => ?_, under := fun _ => 0, under_meas := measurable_const,
            under_nonneg := fun _ => le_rfl, under_le := fun _ => hC }, fun z h s a hs => ?_, fun z h s => ?_, fun _ => rfl⟩
  · cases h with
    | zero => exact hC
    | succ h => rw [e1]; exact (min_le_left _ _).trans (min_le_left _ _)
  · cases h with
    | zero => exact E.cap_nonneg _ _
    | succ h => rw [e1]; exact (min_le_left _ _).trans (min_le_right _ _)
  · dsimp only
    rw [add_zero, e1]
    refine le_min (le_min ((min_le_left _ _).trans (E.cap_le hs)) (min_le_left _ _)) ((min_le_right _ _).trans ?_)
    exact le_ciSup (f := fun a => aim τ M x (planV M E x) z h s a) (Set.finite_range _).bddAbove a
  · unfold exceed
    exact max_eq_left (sub_nonpos.2 (hb _ _ _))

end Exact

/-! ### 9. A world where every hypothesis holds -/

/-- One output has one direction. -/
noncomputable def single : Fan Unit 1 1 where
  ν := Measure.dirac fun _ => 1
  prob := inferInstance
  unit := by
    have : MeasurableSet {u : Unit → ℝ | u ⬝ᵥ u = 1} := measurableSet_eq_fun (by unfold dotProduct; fun_prop) measurable_const
    rw [ae_dirac_iff this]; simp [dotProduct]
  hit x := by
    have m : MeasurableSet {u : Unit → ℝ | 1 * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2} := measurableSet_le measurable_const (by unfold dotProduct; fun_prop)
    have h : (fun _ : Unit => (1 : ℝ)) ∈ {u : Unit → ℝ | 1 * (x ⬝ᵥ x) ≤ (u ⬝ᵥ x) ^ 2} := by simp [dotProduct, pow_two]
    rw [measureReal_def, Measure.dirac_apply' _ m, Set.indicator_of_mem h]; simp

namespace Push

open Bamdp.Value.Gate

/-! The world. Each episode begins at a gate. The agent may push or wait. Waiting opens it with chance one half and teaches nothing; pushing opens it
with chance `Φ(w)`, and what comes back tells of the hidden weight `w`. Each of the other `H - 1` steps pays one if the gate is open. Task and
episodes are those of `Gate` in `BamdpValue`; only what an action shows of the weight is new. -/

variable {H : ℕ}

/-- `true` pushes. -/
noncomputable def setup (H : ℕ) : Setup (ℕ × Bool) (Unit → Bool) Unit Unit where
  φ s a := fun _ => if s.1 = H ∧ a () = true then 1 else 0
  φ_meas := .of_discrete
  v := 1
  v_pos := one_pos
  move s _ y := go H s y
  move_meas := go_meas.comp (measurable_fst.fst.prodMk measurable_snd)

lemma short (s : ℕ × Bool) (a : Unit → Bool) : (setup H).φ s a ⬝ᵥ (setup H).φ s a ≤ 1 := by
  simp only [setup, dotProduct, Fintype.sum_unique]; split_ifs <;> norm_num

/-- The chance that the gate opens. -/
noncomputable def odds (w : ℝ) (a : Unit → Bool) : ℝ := chance (if a () = true then w else 0) 1

lemma opens (W : Unit → Unit → ℝ) (b : Bool) (a : Unit → Bool) :
    ∫ y : Unit → ℝ, (if 0 < y () then (1 : ℝ) else 0) ∂(world (setup H) W ((H, b), a)) = odds (W () ()) a := by
  rw [world_integral]
  have := (coord one_pos (fun j : Unit => (setup H).φ (H, b) a ⬝ᵥ W j) () (F := fun t => if 0 < t then 1 else 0) (chance_int one_pos _)).2
  refine this.trans ?_
  unfold odds chance
  have e : (setup H).φ (H, b) a ⬝ᵥ W () = if a () = true then W () () else 0 := by
    simp only [setup, dotProduct, Fintype.sum_unique, true_and]; split_ifs <;> simp
  rw [e]

/-- Behind the gate every plan earns the same. -/
lemma worth_open (T : Kernel ((ℕ × Bool) × (Unit → Bool)) (Unit → ℝ)) [IsMarkovKernel T] (g : ℕ → ℕ × Bool → Unit → Bool) (b : Bool) :
    ∀ h, h < H → worth (task Unit H) T g h (h, b) = if b then (h : ℝ) else 0
  | 0, _ => by simp [worth]
  | h + 1, hh => by
    have hn : h + 1 ≠ H := by omega
    have ih := worth_open T g b h (by omega)
    have e : ∀ y, (task Unit H).pay (h + 1, b) (g h (h + 1, b)) y + worth (task Unit H) T g h ((task Unit H).move (h + 1, b) (g h (h + 1, b)) y) =
        if b then ((h + 1 : ℕ) : ℝ) else 0 := fun y => by
      rw [pay_eq]
      change _ + worth (task Unit H) T g h (go H (h + 1, b) y) = _
      by_cases h0 : h = 0
      · subst h0; simp [worth, open', hh]
      · have : go H (h + 1, b) y = (h, b) := by simp [go, hn, h0]
        rw [this, ih]
        cases b <;> simp [open', hh]; ring
    rw [worth]
    simp only [e, integral_const, probReal_univ, one_smul]

/-- An episode is worth what its first action makes of the gate. -/
lemma worth_eq (hH : 2 ≤ H) (W : Unit → Unit → ℝ) (g : ℕ → ℕ × Bool → Unit → Bool) :
    worth (task Unit H) (world (setup H) W) g H (H, false) = ((H - 1 : ℕ) : ℝ) * odds (W () ()) (g (H - 1) (H, false)) := by
  obtain ⟨h, rfl⟩ : ∃ h, H = h + 1 := ⟨H - 1, by omega⟩
  have e : ∀ y : Unit → ℝ, (task Unit (h + 1)).pay (h + 1, false) (g h (h + 1, false)) y + worth (task Unit (h + 1)) (world (setup (h + 1)) W) g h
      ((task Unit (h + 1)).move (h + 1, false) (g h (h + 1, false)) y) = (h : ℝ) * if 0 < y () then 1 else 0 := fun y => by
    rw [pay_eq]
    change _ + worth (task Unit (h + 1)) (world (setup (h + 1)) W) g h (go (h + 1) (h + 1, false) y) = _
    have : go (h + 1) (h + 1, false) y = (h, decide (0 < y ())) := by simp [go]
    rw [this, worth_open _ g _ h (by omega)]
    simp [open']
  rw [worth]
  simp only [e]
  rw [integral_const_mul]
  exact congrArg _ (opens W false _)

/-- The best chance there is. -/
noncomputable def top (w : ℝ) : ℝ := max (1 / 2) (chance w 1)

lemma odds_le (w : ℝ) (a : Unit → Bool) : odds w a ≤ top w := by
  unfold odds top; split_ifs
  · exact le_max_right _ _
  · rw [chance_zero one_pos]; exact le_max_left _ _

lemma best_eq (hH : 2 ≤ H) (W : Unit → Unit → ℝ) :
    Frozen.best (task Unit H) (world (setup H) W) H (H, false) = ((H - 1 : ℕ) : ℝ) * top (W () ()) := by
  have D0 : (0 : ℝ) ≤ ((H - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
  refine le_antisymm ?_ ?_
  · obtain ⟨g, -, e⟩ := exists_best_plan (τ := task Unit H) (T := world (setup H) W)
    rw [← e, worth_eq hH]
    exact mul_le_mul_of_nonneg_left (odds_le _ _) D0
  · have k : ∀ a : Unit → Bool, ((H - 1 : ℕ) : ℝ) * odds (W () ()) a ≤ Frozen.best (task Unit H) (world (setup H) W) H (H, false) := fun a => by
      have h := worth_le_best (τ := task Unit H) (T := world (setup H) W) (g := fun _ _ => a) (fun _ => measurable_const) H (H, false)
      rwa [worth_eq hH] at h
    unfold top
    rcases max_choice (1 / 2) (chance (W () ()) 1) with h | h <;> rw [h]
    · have := k fun _ => false
      simpa [odds, chance_zero one_pos] using this
    · have := k fun _ => true
      simpa [odds] using this

/-! ##### How often two plans are close -/

lemma chance_neg (a : ℝ) : chance (-a) 1 = 1 - chance a 1 := by
  rw [chance_sub one_pos, chance_sub one_pos]
  have h := intervalIntegral.integral_comp_neg (a := 0) (b := a) (fun u => Belief.normal 0 1 u)
  have e : ∀ u, Belief.normal 0 1 (-u) = Belief.normal 0 1 u := fun u => by unfold Belief.normal; congr 3; ring
  simp only [e, neg_zero] at h
  rw [h, intervalIntegral.integral_symm]; ring

lemma chance_mono {a b : ℝ} (h : a ≤ b) : chance a 1 ≤ chance b 1 := by
  rw [chance_eq, chance_eq]
  exact setIntegral_mono_set (Belief.normal_integral 0 one_pos).1.integrableOn (Filter.Eventually.of_forall fun u => normal_nonneg' _ _ _)
    (Filter.Eventually.of_forall fun _ hx => le_trans hx h)

/-- One half and `Φ(w)` differ by at least `min(|w|, 1) / (2 √(2 π))`. -/
lemma apart_half (w : ℝ) : b0 / 2 * min |w| 1 ≤ |chance w 1 - 1 / 2| := by
  have b1 := b0_pos
  have pos : ∀ a : ℝ, 0 ≤ a → b0 / 2 * min a 1 ≤ chance a 1 - 1 / 2 := fun a ha => by
    have m0 : 0 ≤ min a 1 := le_min ha zero_le_one
    have h1 := (le_chance m0).trans (chance_mono (min_le_left a 1))
    change 1 / 2 + b0 * _ ≤ _ at h1
    have h2 : min a 1 / 2 ≤ min a 1 - min a 1 ^ 2 / 2 := by nlinarith [min_le_right a 1]
    have := mul_le_mul_of_nonneg_left h2 b1.le
    linarith
  rcases le_total 0 w with h | h
  · rw [abs_of_nonneg h]; exact (pos w h).trans (le_abs_self _)
  · rw [abs_of_nonpos h, ← abs_neg]
    refine (pos (-w) (by linarith)).trans (le_trans (le_of_eq ?_) (le_abs_self _))
    rw [chance_neg]; ring

/-- A gap of the world `w`. At `w = 0` all plans tie, and any number will do. -/
noncomputable def gap (H : ℕ) (w : ℝ) : ℝ := ((H - 1 : ℕ) : ℝ) * (b0 / 2 * if w = 0 then 1 else min |w| 1)

lemma b0_le : b0 ≤ 1 := by
  unfold b0
  exact inv_le_one_of_one_le₀ (Real.one_le_sqrt.2 (by linarith [Real.pi_gt_three]))

lemma le_b0 : 1 / 3 ≤ b0 := by
  unfold b0
  rw [one_div]
  refine inv_anti₀ (Real.sqrt_pos.2 (by linarith [Real.pi_pos])) (Real.sqrt_le_iff.2 ⟨by norm_num, ?_⟩)
  linarith [Real.pi_lt_four]

lemma gap_meas : Measurable (gap H) :=
  (((measurable_const.ite (measurableSet_singleton (0 : ℝ)) (continuous_abs.measurable.min measurable_const)).const_mul _).const_mul _)

lemma gap_mem (hH : 2 ≤ H) (w : ℝ) : 0 < gap H w ∧ gap H w ≤ ((H - 1 : ℕ) : ℝ) := by
  have D0 : (0 : ℝ) < ((H - 1 : ℕ) : ℝ) := Nat.cast_pos.2 (by omega)
  have b1 := b0_pos
  have b2 := b0_le
  have m : 0 < (if w = 0 then 1 else min |w| 1) ∧ (if w = 0 then 1 else min |w| 1) ≤ 1 := by
    split_ifs with h
    · exact ⟨one_pos, le_rfl⟩
    · exact ⟨lt_min (abs_pos.2 h) one_pos, min_le_right _ _⟩
  unfold gap
  refine ⟨by have := m.1; positivity, ?_⟩
  have : b0 / 2 * (if w = 0 then 1 else min |w| 1) ≤ 1 := by nlinarith [m.1, m.2]
  nlinarith

/-- What an action at the gate is worth. -/
lemma look_gate {h : ℕ} (W : Unit → Unit → ℝ) (a : Unit → Bool) :
    look (task Unit (h + 1)) (world (setup (h + 1)) W) h (h + 1, false) a = (h : ℝ) * odds (W () ()) a := by
  obtain ⟨g, -, e⟩ := exists_best_plan (τ := task Unit (h + 1)) (T := world (setup (h + 1)) W)
  have k : ∀ y : Unit → ℝ, (task Unit (h + 1)).pay (h + 1, false) a y + Frozen.best (task Unit (h + 1)) (world (setup (h + 1)) W) h
      ((task Unit (h + 1)).move (h + 1, false) a y) = (h : ℝ) * if 0 < y () then 1 else 0 := fun y => by
    rw [pay_eq]
    change _ + Frozen.best (task Unit (h + 1)) (world (setup (h + 1)) W) h (go (h + 1) (h + 1, false) y) = _
    have : go (h + 1) (h + 1, false) y = (h, decide (0 < y ())) := by simp [go]
    rw [this, ← e, worth_open _ g _ h (by omega)]
    simp [open']
  unfold look
  simp only [k]
  rw [integral_const_mul]
  exact congrArg _ (opens W false a)

lemma gap_holds (hH : 2 ≤ H) (W : Unit → Unit → ℝ) : Gap (rounds (k := Unit) hH) (world (setup H) W) (gap H (W () ())) := fun h s a hh hs => by
  have D0 : (0 : ℝ) ≤ ((H - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
  change (if h + 1 = 0 ∨ h + 1 = H then s = (H, false) else s.1 = h + 1 ∧ h + 1 < H) at hs
  by_cases h1 : h + 1 = H
  swap
  · -- behind the gate all actions do the same
    left
    rw [ite_eq_right (by omega)] at hs
    have hn : s.1 ≠ H := by omega
    have same : ∀ a, look (task Unit H) (world (setup H) W) h s a =
        (if open' H s then 1 else 0) + Frozen.best (task Unit H) (world (setup H) W) h (go H s 0) := fun a => by
      have k : ∀ y : Unit → ℝ, (task Unit H).pay s a y + Frozen.best (task Unit H) (world (setup H) W) h ((task Unit H).move s a y) =
          (if open' H s then 1 else 0) + Frozen.best (task Unit H) (world (setup H) W) h (go H s 0) := fun y => by
        rw [pay_eq]
        have : (task Unit H).move s a y = go H s 0 := by change go H s y = _; unfold go; rw [ite_eq_right hn, ite_eq_right hn]
        rw [this]
      unfold look; simp only [k, integral_const, probReal_univ, one_smul]
    rw [same a]
    refine Eq.trans ?_ (congrArg iSup (funext fun a => (same a).symm))
    rw [ciSup_const]
  subst h1
  rw [ite_eq_left (Or.inr rfl)] at hs
  subst hs
  rw [look_gate, best_eq hH]
  rw [Nat.add_sub_cancel] at D0 ⊢
  have gd : gap (h + 1) (W () ()) = (h : ℝ) * (b0 / 2 * if W () () = 0 then 1 else min |W () ()| 1) := by rw [gap, Nat.add_sub_cancel]
  rw [gd]
  set w := W () ()
  have h0 : odds w a = 1 / 2 ∨ odds w a = chance w 1 := by
    unfold odds; split_ifs
    · exact Or.inr rfl
    · exact Or.inl (chance_zero one_pos)
  by_cases hw : w = 0
  · left
    have : chance w 1 = 1 / 2 := by rw [hw, chance_zero one_pos]
    have t : top w = 1 / 2 := by rw [top, this, max_self]
    rw [t]; rcases h0 with h | h <;> rw [h]; rw [this]
  · rw [ite_eq_right hw]
    have gp := mul_le_mul_of_nonneg_left (apart_half w) D0
    rcases le_total (1 / 2) (chance w 1) with h | h
    · rw [abs_of_nonneg (sub_nonneg.2 h)] at gp
      have t : top w = chance w 1 := max_eq_right h
      rw [t]
      rcases h0 with e | e <;> rw [e]
      · right; linarith
      · left; rfl
    · rw [abs_of_nonpos (sub_nonpos.2 h)] at gp
      have t : top w = 1 / 2 := max_eq_left h
      rw [t]
      rcases h0 with e | e <;> rw [e]
      · left; rfl
      · right; linarith

/-- `P = 1`, `S = 0`: the hidden weight is standard normal. -/
noncomputable def start : Bel Unit Unit Unit := blank Unit

lemma drawn_eq (s : ℕ × Bool) : drawn (setup H) start s = drawn (Gate.world Unit H) (prior Unit one_pos) (H, false) := by
  have a : drawn (setup H) start s = volume.withDensity fun W => ENNReal.ofReal (Belief.belief ((1 : ℝ) • (1 : Matrix Unit Unit ℝ)) 0 W) :=
    densKer_apply (Bamdp.Gaussian.model (setup H)).belief_meas _
  have b : drawn (Gate.world Unit H) (prior Unit one_pos) (H, false) =
      volume.withDensity fun W => ENNReal.ofReal (Belief.belief ((1 : ℝ) • (1 : Matrix Unit Unit ℝ)) 0 W) :=
    densKer_apply (Bamdp.Gaussian.model (Gate.world Unit H)).belief_meas _
  rw [a, b]

/-- Small gaps are rare. -/
lemma gap_rare (hH : 2 ≤ H) (ε : ℝ) (hε : 0 < ε) (s : ℕ × Bool) :
    (drawn (setup H) start s).real {W | gap H (W () ()) ≤ ε} ≤ 6 / ((H - 1 : ℕ) : ℝ) * ε := by
  have D0 : (0 : ℝ) < ((H - 1 : ℕ) : ℝ) := Nat.cast_pos.2 (by omega)
  set D := ((H - 1 : ℕ) : ℝ) with hD
  have b1 := b0_pos
  have b3 := le_b0
  set e := 2 * ε / (D * b0) with he
  have e0 : 0 < e := by positivity
  have eε : 6 / D * ε = 3 * b0 * e := by rw [he]; field_simp; ring
  rcases le_or_gt 1 e with h1 | h1
  · refine measureReal_le_one.trans ?_
    rw [eε]; nlinarith
  · rw [eε, drawn_eq]
    set S : Set ℝ := Set.Icc (-e) e with hS
    have mS : MeasurableSet S := measurableSet_Icc
    have iF : Integrable fun u => S.indicator (fun _ => (1 : ℝ)) u * Belief.normal 0 1 u := by
      have := (Belief.normal_integral 0 one_pos).1.indicator mS
      refine this.congr (Filter.Eventually.of_forall fun u => ?_)
      by_cases h : u ∈ S <;> simp [h]
    obtain ⟨p1, p2⟩ := prior_mean (k := Unit) (H := H) one_pos () iF
    have sub : {W : Unit → Unit → ℝ | gap H (W () ()) ≤ ε} ⊆ (fun W : Unit → Unit → ℝ => W () ()) ⁻¹' S := fun W hW => by
      have h : gap H (W () ()) ≤ ε := hW
      have h2 : (if W () () = 0 then 1 else min |W () ()| 1) ≤ e := by
        rw [he, le_div_iff₀ (by positivity)]; unfold gap at h; rw [← hD] at h; linarith
      split_ifs at h2 with h3
      · linarith
      · have : |W () ()| ≤ e := by
          rcases min_choice |W () ()| 1 with h | h <;> rw [h] at h2 <;> linarith
        exact abs_le.1 this
    refine (measureReal_mono sub).trans ?_
    have mc : Measurable fun W : Unit → Unit → ℝ => W () () := (measurable_pi_apply ()).comp (measurable_pi_apply ())
    have e1 : (drawn (Gate.world Unit H) (prior Unit one_pos) (H, false)).real ((fun W : Unit → Unit → ℝ => W () ()) ⁻¹' S) =
        ∫ W, S.indicator (fun _ => (1 : ℝ)) (W () ()) ∂(drawn (Gate.world Unit H) (prior Unit one_pos) (H, false)) := by
      rw [← integral_indicator_one (mc mS)]; rfl
    rw [e1, p2]
    have dens : ∀ u, Belief.normal 0 1 u ≤ b0 := fun u => by
      unfold Belief.normal b0
      rw [mul_one]
      refine mul_le_of_le_one_right (by positivity) (Real.exp_le_one_iff.2 ?_)
      have : (0 : ℝ) ≤ 1⁻¹ * (u - 0) ^ 2 := by positivity
      linarith
    have iS : Integrable (S.indicator fun _ => b0) := (integrable_indicator_iff mS).2 (integrableOn_const (by simp [hS]))
    refine (integral_mono iF iS fun u => ?_).trans ?_
    · by_cases h : u ∈ S <;> simp [h, dens u]
    · rw [integral_indicator mS, setIntegral_const, hS, Real.volume_real_Icc_of_le (by linarith), smul_eq_mul]; nlinarith

/-! ##### Both rates, one rule -/

/-- What there is to learn: `log (1 + N H)`. -/
noncomputable def info (H N : ℕ) : ℝ := Real.log (1 + (N * H : ℕ))

/-- The one parameter of the rule. -/
noncomputable def knob (R : ℝ) (H N : ℕ) : ℝ := R + 4 * info H N

lemma info_ge (hH : 2 ≤ H) {N : ℕ} (hN : 0 < N) : 1 ≤ info H N ∧ Real.log N + Real.log 2 ≤ info H N := by
  have n0 : (1 : ℝ) ≤ N := Nat.one_le_cast.2 hN
  have h2 : (2 : ℝ) ≤ H := by exact_mod_cast hH
  have e : (2 : ℝ) * N ≤ (N * H : ℕ) := by push_cast; nlinarith
  constructor
  · have h1 : Real.exp 1 ≤ 3 := exp_one_bounds.2.trans (by norm_num)
    rw [info, Real.le_log_iff_exp_le (by positivity)]
    linarith
  · rw [← Real.log_mul (by positivity) (by norm_num)]
    exact Real.log_le_log (by positivity) (by linarith)

lemma room_start (N : ℕ) : room (setup H).v 1 (N * H) start.1.1.1 = info H N := by
  have := room_blank (k := Unit) (H := H) N
  refine this.trans ?_
  simp [Gate.info, info]

/-- **All hypotheses hold together, and one rule has both rates.** `H ≥ 2` steps per episode, `N` episodes, `J = log (1 + N H)`, `β = R + 4 J`, a rule
that refreezes at any threshold `r ≥ 1 / 2`, any critic that solves its own equation. Against whoever knows the world the rule loses at most
`(H - 1) (7.6 √(β N J) + 4 J + 1)` in every world with `w² ≤ R`. In the mean over a standard normal `w` it loses at most
`(H - 1) (1 + 5 J + 294 β J (1 + log (1 + N)))`, and so earns within that of any policy, the Bayes optimum included. -/
theorem both {R r : ℝ} (hR : 0 ≤ R) (hr : 1 / 2 ≤ r) (hH : 2 ≤ H) {N : ℕ} (hN : 0 < N) :
    let J := info H N
    let β := knob R H N
    let earns := fun (W : Unit → Unit → ℝ) (π : Policy (Unit → Bool) (ℝ × (Unit → ℝ))) =>
      (real (task Unit H) (Frozen.world (setup H) W)).ret (H, false) π Prod.fst 1 (N * H)
    let knows := fun W : Unit → Unit → ℝ => N * (((H - 1 : ℕ) : ℝ) * max (1 / 2) (chance (W () ()) 1))
    let μ := drawn (setup H) start (H, false)
    (∃ c : Claims (task Unit H) (notebook (setup H) (noNotes Unit)) (rounds hH), Raises (allow (setup H) β) c ∧
        (∀ z h s, exceed (allow (setup H) β) c z h s = 0) ∧ ∀ z, c.under z = 0) ∧
      ∀ c : Claims (task Unit H) (notebook (setup H) (noNotes Unit)) (rounds hH), Raises (allow (setup H) β) c →
        (∀ z h s, exceed (allow (setup H) β) c z h s = 0) → (∀ z, c.under z = 0) →
        let rule := refreeze r c ((H, false), start, start, H)
        (∀ W π, earns W π ≤ knows W) ∧
        (∀ W, W () () ^ 2 ≤ R → knows W - earns W rule ≤ ((H - 1 : ℕ) : ℝ) * (7.6 * √(β * N * J) + 4 * J + 1)) ∧
        ∫ W, (knows W - earns W rule) ∂μ ≤ ((H - 1 : ℕ) : ℝ) * (1 + 5 * J + 294 * β * J * (1 + Real.log (1 + N))) ∧
        ∀ π, ∫ W, earns W π ∂μ - ∫ W, earns W rule ∂μ ≤ ((H - 1 : ℕ) : ℝ) * (1 + 5 * J + 294 * β * J * (1 + Real.log (1 + N))) := by
  intro J β earns knows μ
  have C0 : (0 : ℝ) < ((H - 1 : ℕ) : ℝ) := Nat.cast_pos.2 (by omega)
  obtain ⟨J1, J2⟩ := info_ge hH hN
  have n1 : (1 : ℝ) ≤ N := Nat.one_le_cast.2 hN
  have ln0 := Real.log_nonneg n1
  have J0 : 0 < J := by change 1 ≤ J at J1; linarith
  change 1 ≤ J at J1
  change _ ≤ J at J2
  have hβe : β = R + 4 * J := rfl
  have β0 : 0 < β := by linarith
  have H0 : 0 < H := by omega
  refine ⟨exact_aim _ (rounds hH) C0.le (fun _ => measurable_const) allow_meas, fun c hc hex hun => ?_⟩
  intro rule
  have ek : ∀ W, knows W = N * Frozen.best (task Unit H) (world (setup H) W) H (H, false) := fun W => by rw [best_eq hH]; rfl
  have l0 : ∀ W, lapse W (1 / 2) r β c ((H, false), start, start, H) (N * H) = 0 := fun W => by
    have h0 : ∀ p, slip (1 / 2) β c p = 0 := fun p => by unfold slip; simp [hex, hun]
    unfold lapse
    simp only [h0, integral_zero, Finset.sum_const_zero]
  have le : ∀ W π, earns W π ≤ knows W := fun W π => by rw [ek]; exact ret_le_episodes (T := world (setup H) W) (rounds hH) N π
  have sl := slack_half
  have s0 : 0 < slack (1 / 2) := slack_pos (by norm_num)
  have ir : ∀ π, Integrable (fun W => earns W π) μ := fun π => (mixed_ret (G := setup H) (τ := task Unit H) (fun _ _ _ => rfl) start (H, false) π (N * H)).1
  have ik : Integrable knows μ := by
    refine Integrable.of_bound (C := N * ((H - 1 : ℕ) : ℝ)) ?_ (Filter.Eventually.of_forall fun W => ?_)
    · exact (((measurable_const.max (chance_meas.comp ((measurable_pi_apply ()).comp (measurable_pi_apply ())))).const_mul _).const_mul _).aestronglyMeasurable
    · have h := chance_mem (W () ())
      have h1 : max (1 / 2) (chance (W () ()) 1) ≤ 1 := max_le (by norm_num) h.2
      have h2 : 0 ≤ max (1 / 2) (chance (W () ()) 1) := le_max_of_le_left (by norm_num)
      rw [Real.norm_of_nonneg (by positivity)]
      exact mul_le_mul_of_nonneg_left (mul_le_of_le_one_right C0.le h1) (Nat.cast_nonneg _)
  have mean : ∫ W, (knows W - earns W rule) ∂μ ≤ ((H - 1 : ℕ) : ℝ) * (1 + 5 * J + 294 * β * J * (1 + Real.log (1 + N))) := by
    have h := rate_prior (E := rounds hH) (θ := 1 / 2) single (by norm_num) (by norm_num) one_pos one_pos β0 J0 C0 (by norm_num) hr H0 zero_le_one short c hc start hN
      (room_start N).le (by
        have : Real.log (1 / (1 - 1 / 2)) = Real.log 2 := by norm_num
        rw [this]; simp only [Fintype.card_unit, Nat.cast_one, one_mul, div_one, Real.log_one, mul_zero, add_zero]
        have := Real.log_nonneg (show (1 : ℝ) ≤ 2 by norm_num)
        linarith) (Δ := fun W => gap H (W () ()))
      (gap_meas.comp ((measurable_pi_apply ()).comp (measurable_pi_apply ()))) (fun W => (gap_mem hH _).1) (fun W => (gap_mem hH _).2) (gap_holds hH)
      (K := 6 / ((H - 1 : ℕ) : ℝ)) (by positivity) (fun ε hε => gap_rare hH ε hε _) (ik.sub (ir rule)) fun W => by
        rw [l0]; simp only [Pi.sub_apply, ek]; exact le_of_eq (by ring)
    refine h.trans ?_
    set D := ((H - 1 : ℕ) : ℝ)
    set A := 272 * slack (1 / 2) * β * J with hA
    have e1 : 6 / D * (136 / 3 * slack (1 / 2) * β * D ^ 2 * J) = D * A := by rw [hA]; field_simp; ring
    have s1 : 1 / 2 ≤ slack (1 / 2) := by
      have h := Real.add_one_le_exp (1 / 2 : ℝ)
      unfold slack; rw [le_div_iff₀ (by norm_num)]; nlinarith
    have A1 : 1 ≤ A := by
      have : 1 ≤ β * J := one_le_mul_of_one_le_of_one_le (by linarith) J1
      rw [hA, mul_assoc]; nlinarith
    have A2 : A ≤ 294 * β * J := by
      have : 0 < β * J := by positivity
      rw [hA]; nlinarith
    rw [e1]
    have e2 : N * D / (D * A) ≤ N := by
      rw [mul_comm (N : ℝ) D, mul_div_mul_left _ _ C0.ne']
      exact div_le_self (Nat.cast_nonneg _) A1
    have e3 : Real.log (1 + N * D / (D * A)) ≤ Real.log (1 + N) := Real.log_le_log (by positivity) (by linarith)
    have ll : 0 ≤ Real.log (1 + (N : ℝ)) := Real.log_nonneg (by linarith)
    have e4 : D * A * (1 + Real.log (1 + N * D / (D * A))) ≤ D * (294 * β * J * (1 + Real.log (1 + N))) := by
      rw [mul_assoc]
      refine mul_le_mul_of_nonneg_left ?_ C0.le
      exact mul_le_mul A2 (by linarith) (by have : 0 ≤ Real.log (1 + N * D / (D * A)) := Real.log_nonneg (by have : 0 ≤ N * D / (D * A) := by positivity
                                                                                                             linarith)
                                            linarith) (by positivity)
    have e5 : D * (1 + 7 / 3 * (J / (1 / 2))) ≤ D * (1 + 5 * J) := mul_le_mul_of_nonneg_left (by linarith) C0.le
    linarith
  refine ⟨le, fun W hW => ?_, mean, fun π => ?_⟩
  · have h := rate_every (E := rounds hH) single one_pos one_pos β0 J0 C0 (by norm_num) hr H0 zero_le_one short c hc start hN (room_start N).le W (by
      have := (far_le W start).trans (off_blank W).le
      rw [dotProduct, Fintype.sum_unique] at this
      simp only [div_one, Real.log_one, mul_zero, add_zero, one_mul]
      have : far W start ≤ R := this.trans (by rw [← pow_two]; exact hW)
      have := Real.log_nonneg (show (1 : ℝ) ≤ 2 by norm_num)
      linarith)
    rw [l0, add_zero, ← ek] at h
    refine h.trans (mul_le_mul_of_nonneg_left ?_ C0.le)
    have p : 0 ≤ β * N * J := by positivity
    have : 7.3 * √(slack (1 / 2) * β * (N * J)) ≤ 7.6 * √(β * N * J) := by
      have e : (7.6 : ℝ) * √(β * N * J) = 7.3 * √((7.6 / 7.3) ^ 2 * (β * N * J)) := by
        rw [Real.sqrt_mul (show (0 : ℝ) ≤ (7.6 / 7.3) ^ 2 by norm_num), Real.sqrt_sq (show (0 : ℝ) ≤ 7.6 / 7.3 by norm_num)]; ring
      rw [e]
      refine mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt ?_) (by norm_num)
      have := mul_le_mul_of_nonneg_right (show slack (1 / 2) ≤ (7.6 / 7.3) ^ 2 by norm_num at sl ⊢; linarith) p
      linarith
    linarith
  · rw [← integral_sub (ir π) (ir rule)]
    exact (integral_mono ((ir π).sub (ir rule)) (ik.sub (ir rule)) fun W => sub_le_sub_right (le W π) _).trans mean

end Push

section Axioms

#print axioms gap_loss
#print axioms any_loss
#print axioms rate_every
#print axioms rate_gap
#print axioms exists_gap
#print axioms rate_prior
#print axioms rate_bayes
#print axioms exact_aim
#print axioms Push.both

end Axioms

end Bamdp.Clip
