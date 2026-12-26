import BamdpHeldPrice

/-!
# A reading of `BamdpHeldPrice`

* `promise_times`: a plan promises at `κ` at most `κ` times what it does at 1. `κ` hides nothing that grows.
* `own_count`: to choose a plan the agent needn't know the best way by the mean nor its critic's error. It counts beside its own way by the mean, and may miss the least by `δ`, paid once.
* `told_most`: `b = L B / Y²` with kicks too.
* `stuck`: held by a way that tells nothing, the agent never plans again.
* `corner_held`: at a corner, where the way by the mean is right, an old mean costs over `κ` times a fresh one in the mean, up to `2 κ` times.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace HeldPrice
namespace Checks
open Gaussian hiding doubt doubt_nonneg
open PricedEpisodes
open KeepLiving (lacks fall fall_asks above_line)

/-! ### `κ` hides nothing that grows -/

section Kappa
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : Matrix k k ℝ} {ε e₀ : ℝ}

lemma owed_times (hF : F.PosSemidef) (hκ : 1 ≤ κ) {e : ℝ} (he : 0 ≤ e) (u : U) : ∀ j n P, P.PosDef → owed B Y g F κ e u j n P ≤ κ * owed B Y g F 1 e u j n P
  | 0, n, P, hP => by
    have h1 := sum_nonneg fun i (_ : i ∈ range n) => doubt_nonneg (g := g) (known_pos hP hF i)
    have h2 : (0 : ℝ) ≤ n * e := by positivity
    simp only [owed, left]; nlinarith
  | _ + 1, 0, _, _ => by simp [owed]
  | j + 1, n + 1, P, hP => by
    simp only [owed]; rw [mul_sum]
    refine sum_le_sum fun o _ => ?_
    have := mul_le_mul_of_nonneg_left (owed_times hF hκ he u j n _ (hP.add_posSemidef (told_psd B (Y := Y) L u o))) (B.nn u o)
    linarith

/-- **Every plan promises at `κ` at most `κ` times what it promises at 1**, whatever the body, `N` and what is known. -/
theorem promise_times (hF : F.PosSemidef) (hκ : 1 ≤ κ) (hε : 0 ≤ ε) (he : 0 ≤ e₀) (up : ∀ v u, B.pay v u ≤ top v) (n : ℕ) (h : H) (p : U × ℕ) :
    promise B M top g F κ ε e₀ n h p ≤ κ * promise B M top g F 1 ε e₀ n h p := by
  have h1 := owed_times (B := B) (Y := Y) (g := g) hF hκ (add_nonneg he hε) p.1 p.2 n _ (M.pos h).inv
  have h2 : 0 ≤ p.2 * (top (M.mean h) - B.pay (M.mean h) p.1 + ε + doubt g (M.C h)⁻¹) := mul_nonneg (Nat.cast_nonneg _) (add_nonneg (by linarith [up (M.mean h) p.1]) (doubt_nonneg (M.pos h).inv))
  simp only [promise]; nlinarith
end Kappa

/-! ### Stuck: the promise kept, and a loss as long as life -/

section Stuck
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {base : H → U} {plan : ℕ → H → U × ℕ}

/-- What is the same at every record an episode may leave is so before it. -/
lemma tell_same (hY : 0 < Y) {f : (k → ℝ) → H → ℝ≥0∞} (u o) (w : k → ℝ) (b : ℝ≥0∞) (l) : ∀ h,
    (∀ h', (M.C h')⁻¹ = (M.C h)⁻¹ + B.told Y l u o → f w h' = b) → B.tell M f u o l w h = b := by
  induction l with
  | zero => exact fun h hb => hb h (by simp [Body.told])
  | succ l ih =>
    intro h hb
    have hY2 : 0 < Y ^ 2 := by positivity
    simp only [Body.tell]
    calc _ = ∫⁻ y, nrm Y (B.key l u o ⬝ᵥ w) y * b := lintegral_congr fun y => by
          rw [ih _ fun h' hh => hb h' (by rw [hh, M.C_nx, Belief.stepP_inv hY2 (M.pos h), B.told_succ]; abel)]
      _ = b := nrm_times hY2 _ _

/-- **Once it lives by a way that tells nothing it never plans again**, whatever `plan` would say, and loses in every world the whole of what that way lacks there, episode after episode. -/
theorem stuck (hY : 0 < Y) (hκ : 1 ≤ κ) {u : U} (quiet : ∀ o, B.told Y L u o = 0) (i : ℕ) {P : Matrix k k ℝ} (w : k → ℝ) (n : ℕ) : ∀ h, (M.C h)⁻¹ = P →
    loses B M top base plan κ n (false, u, i, P) w h = n * ENNReal.ofReal (top w - B.pay w u) := by
  induction n with
  | zero => intro h _; simp [loses]
  | succ n ih =>
    intro h hh
    have t : turn M base plan κ (n + 1) (false, u, i, P) h = (u, (false, u, i, P)) := by
      have : Under (M.C h)⁻¹ (κ • P) := fun y => by
        rw [hh, smul_mulVec, dotProduct_smul, smul_eq_mul]
        have := form_nonneg (hh ▸ (M.pos h).inv) y
        nlinarith
      simp [turn, this]
    simp only [loses, t]
    have e : ∀ o, B.tell M (loses B M top base plan κ n (false, u, i, P)) u o L w h = n * ENNReal.ofReal (top w - B.pay w u) := fun o =>
      tell_same hY u o w _ L h fun h' hh' => ih h' (by rw [hh', quiet, add_zero, hh])
    simp only [e]
    rw [← sum_mul, KeepLiving.chances, one_mul]; push_cast; ring
end Stuck

/-! ### A plan by the agent's own counting -/

section Own
variable {k ι H U O : Type*} [Fintype k] [DecidableEq k] [Fintype ι] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y κ : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {g : ι → k → ℝ} {F : Matrix k k ℝ} {ε e₀ : ℝ} {base : H → U} {plan : ℕ → H → U × ℕ}

/-- What a plan costs as the agent can count it: beside its own way by the mean, not beside the best, and without its critic's error `e₀`, which it doesn't know. -/
noncomputable def counted (B : Body k U O L) (M : Mind k H Y) (g : ι → k → ℝ) (F : Matrix k k ℝ) (κ ε : ℝ) (base : H → U) (n : ℕ) (h : H) (p : U × ℕ) : ℝ :=
  p.2 * (B.pay (M.mean h) (base h) - B.pay (M.mean h) p.1 + ε + doubt g (M.C h)⁻¹) + owed B Y g F κ ε p.1 p.2 n (M.C h)⁻¹

lemma owed_err (e : ℝ) (u : U) : ∀ j n P, j ≤ n → owed B Y g F κ (e + ε) u j n P = owed B Y g F κ ε u j n P + ((n : ℝ) - j) * e
  | 0, n, P, _ => by simp only [owed, left]; push_cast; ring
  | _ + 1, 0, _, h => absurd h (by omega)
  | j + 1, n + 1, P, h => by
    simp only [owed]
    rw [sum_congr rfl fun o _ => by rw [owed_err e u j n _ (by omega), mul_add], sum_add_distrib, ← sum_mul, B.one]
    push_cast; ring

lemma promise_counted (Q : Lives B M top g F ε e₀ base) {n : ℕ} (h : H) {p : U × ℕ} (hp : p.2 ≤ n) : promise B M top g F κ ε e₀ n h p ≤ counted B M g F κ ε base n h p + n * e₀ := by
  have h1 := mul_le_mul_of_nonneg_left (Q.near h) (Nat.cast_nonneg (α := ℝ) p.2)
  rw [promise, counted, owed_err _ _ _ _ _ hp]; nlinarith

/-- **The best way needn't be known to choose a plan.** The agent counts beside its own way by the mean. If its first plan is within `δ` of a plan `(u, j)` by that count, and each later one counts no more than living by the mean, it loses at most what `(u, j)` gives away and leaves, `δ` once, and its mean critic's error `e₀` an episode. -/
theorem own_count (Q : Lives B M top g F ε e₀ base) (mp : ∀ n, Measurable (plan n)) (hκ : 1 ≤ κ) (hfit : ∀ n h, (plan n h).2 ≤ n) {N : ℕ}
    (hgood : ∀ n < N, ∀ h, counted B M g F κ ε base n h (plan n h) ≤ left g F κ ε n (M.C h)⁻¹) (h : H) {δ : ℝ} (u : U) (j : ℕ)
    (first : counted B M g F κ ε base N h (plan N h) ≤ counted B M g F κ ε base N h (u, j) + δ) :
    ∫⁻ w, M.bel h w * life B M top base plan κ N w h ≤ ENNReal.ofReal (j * (top (M.mean h) - B.pay (M.mean h) u + ε + doubt g (M.C h)⁻¹) + owed B Y g F κ ε u j N (M.C h)⁻¹ + N * e₀ + δ) := by
  refine (keeps_promise Q mp hκ hfit (fun n hn h => ?_) h).trans (ENNReal.ofReal_le_ofReal ?_)
  · refine (promise_counted Q h (hfit n h)).trans ?_
    have := hgood n hn h
    simp only [left] at this ⊢; linarith
  · refine (promise_counted Q h (hfit N h)).trans ?_
    have h1 := mul_le_mul_of_nonneg_left (Q.up (M.mean h) (base h)) (Nat.cast_nonneg (α := ℝ) j)
    simp only [counted] at first ⊢; nlinarith
end Own

/-! ### `b` with kicks -/

/-- With kicks too `b = L B / Y²` holds in `few_plans`, if no key met on any course is longer than `√B`. -/
theorem told_most {k U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y b : ℝ} (B : Body k U O L) (hb : ∀ l u o, B.key l u o ⬝ᵥ B.key l u o ≤ b) (u o) : (B.told Y L u o).trace ≤ L * (b / Y ^ 2) := by
  rw [Body.told, trace_sum]
  refine (Finset.sum_le_sum fun l _ => (?_ : _ ≤ b / Y ^ 2)).trans (by simp)
  rw [trace_smul, trace_vecMulVec, smul_eq_mul, ← div_eq_inv_mul]
  exact div_le_div_of_nonneg_right (hb _ _ _) (sq_nonneg _)

/-! ### At a corner -/

section Corner
open ProbabilityTheory

/-- What the better of two ways pays in the mean, one paid `x` and one nought, `x` normal round nought with spread `s`. -/
noncomputable def better (s : ℝ≥0) : ℝ := ∫ x, max x 0 ∂gaussianReal 0 s

lemma better_root (s : ℝ≥0) : better s = √s * better 1 := by
  have h : (gaussianReal 0 1).map (fun x => √(s : ℝ) * x) = gaussianReal 0 s := by
    rw [gaussianReal_map_const_mul, mul_zero, mul_one]
    congr 1; ext; exact Real.sq_sqrt s.2
  rw [better, ← h, integral_map (by fun_prop) (by fun_prop), better, ← integral_const_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun x => ?_)
  simp only
  rw [mul_max_of_nonneg _ _ (Real.sqrt_nonneg _), mul_zero]

lemma better_pos : 0 < better 1 := by
  have hi : Integrable (fun x : ℝ => max x 0) (gaussianReal 0 1) := ((memLp_id_gaussianReal 1).integrable le_rfl).pos_part
  rw [better, integral_pos_iff_support_of_nonneg (f := fun x : ℝ => max x 0) (fun x => le_max_right _ _) hi]
  have : Set.Ioi (0 : ℝ) ⊆ Function.support fun x : ℝ => max x 0 := fun x hx => by
    simp only [Function.mem_support]; rw [max_eq_left (le_of_lt hx)]; exact ne_of_gt hx
  refine lt_of_lt_of_le ?_ (measure_mono this)
  rw [pos_iff_ne_zero]
  intro h0
  have h1 := gaussianReal_absolutelyContinuous' 0 (one_ne_zero : (1 : ℝ≥0) ≠ 0) h0
  simp at h1

/-- **At a corner an old mean costs more than `κ` times**: two ways, paid `w` and nought, `w` believed normal round nought. The way made by the mean lacks `better 1` an episode. Made afresh when it is `κ` times surer it lacks `better 1 - better (1 - 1/κ)`: by then the mean itself has spread `1 - 1/κ`. The first is over `κ` times the second and at most `2 κ` times: `κ (1 + √(1 - 1/κ))`, 3.4 at `κ = 2`. -/
theorem corner_held {κ : ℝ≥0} (hκ : 1 < κ) : better 1 = κ * (1 + √(1 - 1 / (κ : ℝ))) * (better 1 - better (1 - 1 / κ)) ∧ κ * (better 1 - better (1 - 1 / κ)) < better 1 := by
  have k0 : (1 : ℝ) < κ := by exact_mod_cast hκ
  have p := better_pos
  have e : ((1 - 1 / κ : ℝ≥0) : ℝ) = 1 - 1 / (κ : ℝ) := by
    rw [NNReal.coe_sub (by rw [div_le_one (by positivity)]; exact hκ.le)]; simp
  rw [better_root (1 - 1 / κ), e]
  have r0 : 0 < 1 - 1 / (κ : ℝ) := by rw [sub_pos, div_lt_one (by linarith)]; exact k0
  set r := √(1 - 1 / (κ : ℝ)) with hr
  have r1 : 0 < r := Real.sqrt_pos.2 r0
  have r2 : r ^ 2 = 1 - 1 / (κ : ℝ) := Real.sq_sqrt r0.le
  have r3 : (κ : ℝ) * (1 - r ^ 2) = 1 := by rw [r2]; field_simp; ring
  have h1 : better 1 = κ * (1 + r) * (better 1 - r * better 1) := by
    calc better 1 = (κ * (1 - r ^ 2)) * better 1 := by rw [r3, one_mul]
      _ = _ := by ring
  refine ⟨h1, ?_⟩
  have h2 : 0 < κ * (better 1 - r * better 1) := by
    have : r < 1 := by nlinarith [show 0 < 1 / (κ : ℝ) by positivity]
    exact mul_pos (by linarith) (by nlinarith)
  nlinarith [mul_pos r1 h2]
end Corner
end Checks
end HeldPrice
end Bamdp

#print axioms Bamdp.HeldPrice.Checks.promise_times
#print axioms Bamdp.HeldPrice.Checks.own_count
#print axioms Bamdp.HeldPrice.Checks.told_most
#print axioms Bamdp.HeldPrice.Checks.stuck
#print axioms Bamdp.HeldPrice.Checks.corner_held
