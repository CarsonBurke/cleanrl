import BamdpEpisodicGauss

/-!
# Planning with a frozen memory

`N` episodes of `H` steps. An outcome is `W φ(s, a)` plus Gaussian noise. The next state is a known function of state, action and outcome, and
so is the pay, which may thus carry a price on the action.

The rule. While an episode lasts, the memory `(P, S)` it started with is frozen. A critic `V z h s` is trained for that memory `z`: its target
is pay, plus the bonus `κ φᵀPφ / (2 v)`, plus its own value of the next state, averaged over outcomes of the one world `N(Sᵀφ, v)`. No memory
is imagined changing. Values are clipped to what the episode can still pay. The live memory is written at every step and replaces the frozen
one when the episode ends.

`kda_loss` and `kda_rate` bound the loss in one fixed world `W`, against every history-dependent policy, for a prior that may be wrong.
`P` is `d × d`, an outcome has `m` numbers, an episode pays at most `C`, and `J` bounds the log det room of the whole life, about `d log (N H)`.
`κ` is tuned to `N`, `J` and a guess `β`. For pay in `[0, 1]` and a critic without error the loss is at most `H (3.6 √(N β J) + 2 J)` in every
world with `|W - S₀|² + m J ≤ β`, the square taken in units of `P₀`. Where the guess is too low only `kda_loss` speaks. `kda_rate_mean` is for
the agent whose `κ` is tuned with `m d` in place of `β`. In the mean over worlds drawn from the prior its loss, less critic errors, has that rate
with `m d` in place of `β`. `Cart` is a world where all hypotheses hold.

The critic may be wrong anywhere. Its error enters in two ways, both in `visited`, each in the mean over the agent's own life. What it claims
beyond its target counts twice, only at the state and action where the agent is. What it falls short by is charged once per episode. In
`kda_rate_path` and `kda_rate_best_path` that charge is the shortfall summed along the path that one plan `g` takes through the world the
frozen memory predicts, `g` being any plan compared with, or a best plan of the true world. In `kda_rate`, for a `Critic`, it is a bound over all states
and actions, `H` times. A bonus paid too small is a shortfall like any other. Errors add up: a claim wrong by `ε` both ways at every
step costs up to `3 ε H` per episode. The path of the best plan is not known to the agent, so the charge cannot be checked while learning.

How. The critic is optimistic up to `C² (squared distance) / (8 κ)` per episode and its own shortfall (`optimism`), and the
bonus pays for the change of world on the agent's own path (`claim`). Both use a change of world in relative entropy, so no `√H`. A frozen bonus is compared with the information
gained now; an episode in which `log det P` falls by `ℓ` is written off at price `C`, and there are at most `J / ℓ` of those. This is a step of
the proof. The agent never looks at the determinant; `J` enters only through the choice of `κ`.

Borrowed: optimism with a quadratic bonus and value-targeted regression (UCRL-VTR, linear mixture MDPs), write-offs by determinant (rarely
switching linear bandits), a quadratic potential in place of the total-variance argument of horizon-free bounds, posterior sampling's
second draw for the mean over the prior. The world is that of the kernelised nonlinear regulator (LC3, Kakade et al. 2020). Freezing a
point estimate and planning with a covariance bonus is PlanEx (2023). The rule is not new in kind.

Assumed: `φ`, `move`, `pay` and the noise level `v` are known; noise is Gaussian and independent; features are bounded; actions are finite; pay is
never negative, bounded, and at most `C` per episode; every episode has `H` steps and starts in the same state; the memory is written exactly;
`J`, `N` and a guess of `β` are known when `κ` is set; the critic does not change within an episode.
-/

open MeasureTheory ProbabilityTheory Matrix
open scoped ENNReal NNReal

set_option linter.unusedSectionVars false

namespace Bamdp.Frozen

/-! ### 1. Two scalar facts -/

section Scalar

variable {Y : Type*} [MeasurableSpace Y]

/-- `P` can stand in for `T` at price `K`: Gibbs' inequality. -/
def Stand (P T : Measure Y) (K : ℝ) : Prop :=
  ∀ f : Y → ℝ, Measurable f → ∀ B, (∀ y, |f y| ≤ B) → ∫ y, f y ∂P ≤ Real.log (∫ y, Real.exp (f y) ∂T) + K

/-- A value `x` in `[0, C]`, with a charge for being far from the middle. -/
noncomputable def bent (η C x : ℝ) : ℝ := x + η * (x - C / 2) ^ 2

variable {η C : ℝ}

lemma le_bent (hη : 0 ≤ η) (x : ℝ) : x ≤ bent η C x := le_add_of_nonneg_right (mul_nonneg hη (sq_nonneg _))

lemma bent_le (hη : 0 ≤ η) {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ C) : bent η C x ≤ x + η * C ^ 2 / 4 := by
  unfold bent
  have : (x - C / 2) ^ 2 ≤ C ^ 2 / 4 := by nlinarith
  nlinarith

/-- Raising the value by `d` raises the bent value by at most `2 d`. -/
lemma bent_mono (hη : 0 ≤ η) (h : η * C ≤ 1) {x y d : ℝ} (hx0 : 0 ≤ x) (hx : x ≤ C) (hy0 : 0 ≤ y) (hy : y ≤ C) (hd : 0 ≤ d) (hxy : x ≤ y + d) :
    bent η C x ≤ bent η C y + 2 * d := by
  unfold bent
  rcases le_total x y with h1 | h1
  · have e : y + η * (y - C / 2) ^ 2 - (x + η * (x - C / 2) ^ 2) = (y - x) * (1 + η * (x + y - C)) := by ring
    have : -1 ≤ η * (x + y - C) := by nlinarith
    nlinarith [mul_nonneg (sub_nonneg.2 h1) (by linarith : 0 ≤ 1 + η * (x + y - C))]
  · have e : x + η * (x - C / 2) ^ 2 - (y + η * (y - C / 2) ^ 2) = (x - y) * (1 + η * (x + y - C)) := by ring
    have : η * (x + y - C) ≤ 1 := by nlinarith
    nlinarith [mul_nonneg (sub_nonneg.2 h1) (by linarith : 0 ≤ 1 - η * (x + y - C))]

lemma exp_le_cubic {x : ℝ} (h : |x| ≤ 3 / 4) : Real.exp x ≤ 1 + x + 2 / 3 * x ^ 2 := by
  have h1 := Real.exp_bound (x := x) (h.trans (by norm_num)) (n := 3) (by norm_num)
  simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at h1
  have h2 := (abs_le.1 h1).2
  have h3 : |x| ^ 3 ≤ 3 / 4 * x ^ 2 := by
    have : |x| ^ 3 = |x| * x ^ 2 := by rw [← sq_abs x]; ring
    rw [this]; exact mul_le_mul_of_nonneg_right h (sq_nonneg x)
  norm_num at h2 ⊢
  linarith

variable {P T : Measure Y} [IsProbabilityMeasure P] [IsProbabilityMeasure T] {K : ℝ}

lemma bdd_int {μ : Measure Y} [IsFiniteMeasure μ] {f : Y → ℝ} (hf : Measurable f) {B : ℝ} (hB : ∀ y, |f y| ≤ B) : Integrable f μ :=
  Integrable.of_bound hf.aestronglyMeasurable B (Filter.Eventually.of_forall hB)

lemma mean_mem' {μ : Measure Y} [IsProbabilityMeasure μ] {f : Y → ℝ} (hf : Measurable f) {l u : ℝ} (hl : ∀ y, l ≤ f y) (hu : ∀ y, f y ≤ u) :
    l ≤ ∫ y, f y ∂μ ∧ ∫ y, f y ∂μ ≤ u := by
  have hi : Integrable f μ := bdd_int hf (B := max |l| |u|) fun y => abs_le_max_abs_abs (hl y) (hu y)
  exact ⟨by simpa using integral_mono (integrable_const l) hi hl, by simpa using integral_mono hi (integrable_const u) hu⟩

/-- **A plan made in `P`, lived in `T`.** The bend pays for the variance, so what is left is the price `K` over `η`. -/
lemma bent_swap (hK : Stand P T K) (hη : 0 < η) (h : η * C ≤ 1) {f : Y → ℝ} (hf : Measurable f) (h0 : ∀ y, 0 ≤ f y)
    (h1 : ∀ y, f y ≤ C) : bent η C (∫ y, f y ∂P) ≤ ∫ y, bent η C (f y) ∂T + 8 / (3 * η) * K := by
  set u := ∫ y, f y ∂P
  set w := ∫ y, f y ∂T with hw
  obtain ⟨u0, u1⟩ := mean_mem' (μ := P) hf h0 h1
  obtain ⟨w0, w1⟩ := mean_mem' (μ := T) hf h0 h1
  have ab : ∀ y, |f y| ≤ C := fun y => by rw [abs_of_nonneg (h0 y)]; exact h1 y
  have iP : Integrable f P := bdd_int hf ab
  have iT : Integrable f T := bdd_int hf ab
  have m2 : Measurable fun y => (f y - w) ^ 2 := (hf.sub_const w).pow_const 2
  have d1 : ∀ y, |f y - w| ≤ C := fun y => abs_le.2 ⟨by linarith [h0 y], by linarith [h1 y]⟩
  have i2 : Integrable (fun y => (f y - w) ^ 2) T := bdd_int m2 (B := C ^ 2) fun y => by
    rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (d1 y) 2
  set V := ∫ y, (f y - w) ^ 2 ∂T with hV
  have V0 : 0 ≤ V := integral_nonneg fun y => sq_nonneg _
  let c := 3 / 4 * η
  have c0 : 0 < c := by positivity
  have small : ∀ y, |c * (f y - w)| ≤ 3 / 4 := fun y => by
    rw [abs_mul, abs_of_pos c0]
    calc c * |f y - w| ≤ c * C := mul_le_mul_of_nonneg_left (d1 y) c0.le
      _ = 3 / 4 * (η * C) := by ring
      _ ≤ 3 / 4 := by linarith
  have mg : Measurable fun y => c * (f y - w) := (hf.sub_const w).const_mul c
  have k1 := hK _ mg _ small
  have e1 : ∫ y, c * (f y - w) ∂P = c * (u - w) := by
    rw [integral_const_mul, integral_sub iP (integrable_const _)]; simp [u]
  have k2 : ∫ y, Real.exp (c * (f y - w)) ∂T ≤ 1 + 2 / 3 * c ^ 2 * V := by
    have i1 : Integrable (fun y => c * (f y - w)) T := bdd_int mg small
    have ie : Integrable (fun y => Real.exp (c * (f y - w))) T := bdd_int mg.exp (B := Real.exp (3 / 4)) fun y => by
      rw [abs_of_pos (Real.exp_pos _)]; exact Real.exp_le_exp.2 (abs_le.1 (small y)).2
    have := integral_mono (μ := T) ie ((((integrable_const 1).add i1)).add (i2.const_mul (2 / 3 * c ^ 2))) fun y => by
      have := exp_le_cubic (small y)
      simp only [Pi.add_apply]; nlinarith
    refine this.trans (le_of_eq ?_)
    rw [integral_add' ((integrable_const 1).add i1) (i2.const_mul _), integral_add' (integrable_const 1) i1, integral_const_mul,
      integral_const_mul, integral_sub iT (integrable_const _)]
    simp [← hw, ← hV]
  have pos : 0 < ∫ y, Real.exp (c * (f y - w)) ∂T := by
    have := (mean_mem' (μ := T) mg.exp (l := Real.exp (-(3 / 4))) (u := Real.exp (3 / 4)) (fun y => Real.exp_le_exp.2 (abs_le.1 (small y)).1)
      fun y => Real.exp_le_exp.2 (abs_le.1 (small y)).2).1
    exact (Real.exp_pos _).trans_le this
  have k3 : c * (u - w) ≤ 2 / 3 * c ^ 2 * V + K := by
    rw [← e1]; refine k1.trans (add_le_add_left ?_ K)
    have := Real.log_le_sub_one_of_pos pos; linarith
  have e2 : ∫ y, bent η C (f y) ∂T = bent η C w + η * V := by
    have : ∀ y, bent η C (f y) = bent η C w + ((1 + 2 * η * (w - C / 2)) * (f y - w) + η * (f y - w) ^ 2) := fun y => by unfold bent; ring
    simp only [this]
    have j1 : Integrable (fun y => (1 + 2 * η * (w - C / 2)) * (f y - w)) T := (iT.sub (integrable_const w)).const_mul _
    have j2 : Integrable (fun y => η * (f y - w) ^ 2) T := i2.const_mul η
    have j3 : Integrable (fun y => (1 + 2 * η * (w - C / 2)) * (f y - w) + η * (f y - w) ^ 2) T := j1.add j2
    rw [integral_add (integrable_const _) j3, integral_add j1 j2, integral_const_mul, integral_const_mul,
      integral_sub iT (integrable_const _)]
    simp [← hw, ← hV]
  have K0 : 0 ≤ K := by have := hK (fun _ => 0) measurable_const 0 (by simp); simpa using this
  rw [e2]
  have e3 : c * (8 / (3 * η)) = 2 := by simp only [c]; field_simp; norm_num
  have k4 : u - w ≤ η / 2 * V + 4 / (3 * η) * K := by
    have h5 : c * (η / 2 * V + 4 / (3 * η) * K) = 2 / 3 * c ^ 2 * V + K := by simp only [c]; field_simp; ring
    exact le_of_mul_le_mul_left (k3.trans_eq h5.symm) c0
  have := bent_mono hη.le h u0 u1 w0 w1 (d := η / 2 * V + 4 / (3 * η) * K) (by positivity) (by linarith)
  refine this.trans (le_of_eq ?_)
  ring

end Scalar

/-! ### 2. The task, the frozen critic, and the agent -/

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]

/-- What is known in advance: where an outcome leads, and what it pays. Pay may depend on state, action and outcome. -/
structure Task (S A Y : Type*) [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] where
  move : S → A → Y → S
  move_meas : Measurable fun p : (S × A) × Y => move p.1.1 p.1.2 p.2
  pay : S → A → Y → ℝ
  pay_meas : Measurable fun p : (S × A) × Y => pay p.1.1 p.1.2 p.2
  pay_nonneg : ∀ s a y, 0 ≤ pay s a y
  top : ℝ
  pay_le : ∀ s a y, pay s a y ≤ top

/-- Episodes of `H` steps from `s0`, each paying at most `C`. As `Bamdp.Episodes`, with pay that may depend on state and action. -/
structure Rounds (τ : Task S A Y) (H : ℕ) (s0 : S) (C : ℝ) where
  on : ℕ → S → Prop
  start : on H s0
  step : ∀ {h s} a y, on (h + 1) s → on h (τ.move s a y)
  reset : ∀ {s}, on 0 s → s = s0
  cap : ℕ → S → ℝ
  cap_nonneg : ∀ h s, 0 ≤ cap h s
  cap_step : ∀ {h s} a y, on (h + 1) s → τ.pay s a y + cap h (τ.move s a y) ≤ cap (h + 1) s
  cap_le : ∀ {h s}, on h s → cap h s ≤ C

/-- A memory: how it is written, the outcome it predicts, and the bonus it grants. -/
structure Memo (S A Y Z : Type*) [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z] where
  upd : Z → S → A → Y → Z
  upd_meas : Measurable fun p : (Z × (S × A)) × Y => upd p.1.1 p.1.2.1 p.1.2.2 p.2
  guess : Kernel (Z × (S × A)) Y
  markov : IsMarkovKernel guess
  bonus : Z → S → A → ℝ
  bonus_meas : Measurable fun p : Z × (S × A) => bonus p.1 p.2.1 p.2.2
  bonus_nonneg : ∀ z s a, 0 ≤ bonus z s a

attribute [instance] Memo.markov

/-- What a critic for the frozen memory `z` is trained towards: pay, bonus, and its own value of the next state, averaged over the outcomes
`z` predicts. The memory does not move inside this formula. -/
noncomputable def target (τ : Task S A Y) (M : Memo S A Y Z) (V : Z → ℕ → S → ℝ) (z : Z) (h : ℕ) (s : S) (a : A) : ℝ :=
  ∫ y, (τ.pay s a y + V z h (τ.move s a y)) ∂(M.guess (z, (s, a))) + M.bonus z s a

/-- A critic and an actor for every frozen memory, right or wrong. `V z h s` is the value claimed with `h` steps of the episode to go, clipped to
what the episode can still pay. `under z` is what will be charged per step for falling short; nothing is asked of it here. How far a claim
exceeds the target of the action taken is `over`, and is not assumed small. -/
structure Claims (τ : Task S A Y) (M : Memo S A Y Z) {H : ℕ} {s0 : S} {C : ℝ} (E : Rounds τ H s0 C) where
  V : Z → ℕ → S → ℝ
  act : Z → ℕ → S → A
  V_meas : ∀ h, Measurable fun p : Z × S => V p.1 h p.2
  act_meas : ∀ h, Measurable fun p : Z × S => act p.1 h p.2
  V_zero : ∀ z s, V z 0 s = 0
  V_nonneg : ∀ z h s, 0 ≤ V z h s
  V_le : ∀ z h s, V z h s ≤ C
  V_cap : ∀ z {h s}, E.on h s → V z h s ≤ E.cap h s
  under : Z → ℝ
  under_meas : Measurable under
  under_nonneg : ∀ z, 0 ≤ under z
  under_le : ∀ z, under z ≤ C

/-- A critic whose `under z` bounds how far the claim falls short of any action's target, at every state. -/
structure Critic (τ : Task S A Y) (M : Memo S A Y Z) {H : ℕ} {s0 : S} {C : ℝ} (E : Rounds τ H s0 C) extends Claims τ M E where
  low : ∀ z {h s} a, E.on (h + 1) s → min (E.cap (h + 1) s) (target τ M V z h s a) ≤ V z (h + 1) s + under z

variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- How much the critic claims beyond its own target at the action the actor takes. -/
noncomputable def Claims.over (c : Claims τ M E) (z : Z) (h : ℕ) (s : S) : ℝ := max 0 (c.V z (h + 1) s - target τ M c.V z h s (c.act z h s))

/-- State, live memory, frozen memory, steps left in the episode counting this one. -/
abbrev Full (S Z : Type*) := S × Z × Z × ℕ

/-- The live memory is written at every step. The frozen one is replaced by it only when an episode ends. -/
def next (τ : Task S A Y) (M : Memo S A Y Z) (H : ℕ) (x : Full S Z) (a : A) (y : Y) : Full S Z :=
  let z := M.upd x.2.1 x.1 a y
  if x.2.2.2 ≤ 1 then (τ.move x.1 a y, z, z, H) else (τ.move x.1 a y, z, x.2.2.1, x.2.2.2 - 1)

/-- The actor sees the state, the frozen memory and the clock. -/
def Claims.play (c : Claims τ M E) (x : Full S Z) : A := c.act x.2.2.1 (x.2.2.2 - 1) x.1

/-- Error of the critic where the agent stands. -/
noncomputable def Claims.err (c : Claims τ M E) (x : Full S Z) : ℝ := 2 * c.over x.2.2.1 (x.2.2.2 - 1) x.1 + c.under x.2.2.1

/-- Total of `pay + err` over `n` steps of the agent's life in the world `T`. -/
noncomputable def Claims.sum (c : Claims τ M E) (T : Kernel (S × A) Y) : ℕ → Full S Z → ℝ
  | 0, _ => 0
  | n + 1, x => ∫ y, (τ.pay x.1 (c.play x) y + c.err x + c.sum T n (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x))

section Meas

lemma next_meas (H : ℕ) : Measurable fun p : (Full S Z × A) × Y => next τ M H p.1.1 p.1.2 p.2 := by
  have hs : Measurable fun p : (Full S Z × A) × Y => p.1.1.1 := measurable_fst.fst.fst
  have hz : Measurable fun p : (Full S Z × A) × Y => p.1.1.2.1 := measurable_fst.fst.snd.fst
  have hf : Measurable fun p : (Full S Z × A) × Y => p.1.1.2.2.1 := measurable_fst.fst.snd.snd.fst
  have hc : Measurable fun p : (Full S Z × A) × Y => p.1.1.2.2.2 := measurable_fst.fst.snd.snd.snd
  have ha : Measurable fun p : (Full S Z × A) × Y => p.1.2 := measurable_fst.snd
  have hm : Measurable fun p : (Full S Z × A) × Y => τ.move p.1.1.1 p.1.2 p.2 := τ.move_meas.comp ((hs.prodMk ha).prodMk measurable_snd)
  have hu : Measurable fun p : (Full S Z × A) × Y => M.upd p.1.1.2.1 p.1.1.1 p.1.2 p.2 :=
    M.upd_meas.comp ((hz.prodMk (hs.prodMk ha)).prodMk measurable_snd)
  refine Measurable.ite (hc (measurableSet_Iic (a := 1))) (hm.prodMk (hu.prodMk (hu.prodMk measurable_const))) (hm.prodMk (hu.prodMk (hf.prodMk ?_)))
  exact (Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp hc

lemma target_meas (V : Z → ℕ → S → ℝ) (hV : ∀ h, Measurable fun p : Z × S => V p.1 h p.2) (h : ℕ) :
    Measurable fun p : Z × (S × A) => target τ M V p.1 h p.2.1 p.2.2 := by
  have m : StronglyMeasurable fun q : (Z × (S × A)) × Y => τ.pay q.1.2.1 q.1.2.2 q.2 + V q.1.1 h (τ.move q.1.2.1 q.1.2.2 q.2) :=
    ((τ.pay_meas.comp (measurable_fst.snd.prodMk measurable_snd)).add ((hV h).comp (measurable_fst.fst.prodMk
      (τ.move_meas.comp (measurable_fst.snd.prodMk measurable_snd))))).stronglyMeasurable
  exact (m.integral_kernel_prod_right' (κ := M.guess)).measurable.add M.bonus_meas

variable (c : Claims τ M E)

/-- Clocked families are measurable in the clock too. -/
lemma clocked {X B : Type*} [MeasurableSpace X] [MeasurableSpace B] {f : X → ℕ → B} (hf : ∀ n, Measurable fun x => f x n) :
    Measurable fun p : X × ℕ => f p.1 p.2 := measurable_from_prod_countable_left hf

lemma play_meas : Measurable c.play := by
  have := clocked (f := fun (p : Z × S) h => c.act p.1 h p.2) c.act_meas
  exact this.comp ((measurable_snd.snd.fst.prodMk measurable_fst).prodMk
    ((Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp measurable_snd.snd.snd))

lemma over_meas (h : ℕ) : Measurable fun p : Z × S => c.over p.1 h p.2 := by
  have g : Measurable fun p : Z × S => (p.1, (p.2, c.act p.1 h p.2)) := measurable_fst.prodMk (measurable_snd.prodMk (c.act_meas h))
  have t : Measurable fun p : Z × S => target τ M c.V p.1 h p.2 (c.act p.1 h p.2) :=
    (target_meas (τ := τ) (M := M) c.V c.V_meas h).comp (f := fun p : Z × S => (p.1, (p.2, c.act p.1 h p.2))) g
  have d : Measurable fun p : Z × S => c.V p.1 (h + 1) p.2 - target τ M c.V p.1 h p.2 (c.act p.1 h p.2) := (c.V_meas (h + 1)).sub t
  unfold Claims.over
  exact Measurable.max measurable_const d

lemma err_meas : Measurable c.err := by
  have := clocked (f := fun (p : Z × S) h => c.over p.1 h p.2) (over_meas c)
  exact ((this.comp ((measurable_snd.snd.fst.prodMk measurable_fst).prodMk
    ((Measurable.of_discrete (f := fun n : ℕ => n - 1)).comp measurable_snd.snd.snd))).const_mul 2).add (c.under_meas.comp measurable_snd.snd.fst)

lemma target_nonneg (z : Z) (h : ℕ) (s : S) (a : A) : 0 ≤ target τ M c.V z h s a :=
  add_nonneg (integral_nonneg fun _ => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)) (M.bonus_nonneg _ _ _)

lemma over_mem (hC : 0 ≤ C) (z : Z) (h : ℕ) (s : S) : 0 ≤ c.over z h s ∧ c.over z h s ≤ C :=
  ⟨le_max_left _ _, max_le hC (by have := target_nonneg c z h s (c.act z h s); have := c.V_le z (h + 1) s; linarith)⟩

lemma err_mem (hC : 0 ≤ C) (x : Full S Z) : 0 ≤ c.err x ∧ c.err x ≤ 3 * C := by
  have h1 := over_mem c hC x.2.2.1 (x.2.2.2 - 1) x.1
  have h2 := c.under_nonneg x.2.2.1
  have h3 := c.under_le x.2.2.1
  unfold Claims.err; constructor <;> linarith [h1.1, h1.2]

lemma top_nonneg (τ : Task S A Y) (T : Kernel (S × A) Y) [IsMarkovKernel T] (p : S × A) : 0 ≤ τ.top := by
  have : (T p) Set.univ ≠ 0 := by simp
  have : Nonempty Y := by
    by_contra h; rw [not_nonempty_iff] at h; exact this (by simp [Measure.eq_zero_of_isEmpty])
  exact (τ.pay_nonneg p.1 p.2 (Classical.arbitrary Y)).trans (τ.pay_le _ _ _)

lemma pay_meas' (s : S) (a : A) : Measurable (τ.pay s a) := τ.pay_meas.comp (f := fun y => ((s, a), y)) (measurable_const.prodMk measurable_id)
lemma move_meas' (s : S) (a : A) : Measurable (τ.move s a) := τ.move_meas.comp (f := fun y => ((s, a), y)) (measurable_const.prodMk measurable_id)
lemma next_meas' (x : Full S Z) (a : A) : Measurable (next τ M H x a) :=
  (next_meas H).comp (f := fun y => ((x, a), y)) (measurable_const.prodMk measurable_id)
lemma V_meas' (z : Z) (h : ℕ) : Measurable (c.V z h) := (c.V_meas h).comp (f := fun s => (z, s)) (measurable_const.prodMk measurable_id)

variable (T : Kernel (S × A) Y) [IsMarkovKernel T]

lemma sum_mem (hC : 0 ≤ C) : ∀ n, Measurable (c.sum T n) ∧ ∀ x, 0 ≤ c.sum T n x ∧ c.sum T n x ≤ n * (τ.top + 3 * C)
  | 0 => ⟨measurable_const, fun x => by simp [Claims.sum]⟩
  | n + 1 => by
    obtain ⟨m, b⟩ := sum_mem hC n
    have hp : Measurable fun q : Full S Z × Y => c.play q.1 := (play_meas c).comp measurable_fst
    have mm : Measurable fun q : Full S Z × Y => τ.pay q.1.1 (c.play q.1) q.2 + c.err q.1 + c.sum T n (next τ M H q.1 (c.play q.1) q.2) :=
      ((τ.pay_meas.comp ((measurable_fst.fst.prodMk hp).prodMk measurable_snd)).add ((err_meas c).comp measurable_fst)).add
        (m.comp ((next_meas H).comp ((measurable_fst.prodMk hp).prodMk measurable_snd)))
    refine ⟨?_, fun x => ?_⟩
    · exact (mm.stronglyMeasurable.integral_kernel_prod_right' (κ := T.comap (fun x : Full S Z => (x.1, c.play x))
        (measurable_fst.prodMk (play_meas c)))).measurable
    · refine mean_mem' (mm.comp (f := fun y => (x, y)) (measurable_const.prodMk measurable_id))
        (fun y => add_nonneg (add_nonneg (τ.pay_nonneg _ _ _) (err_mem c hC x).1) (b _).1) fun y => ?_
      have := (b (next τ M H x (c.play x) y)).2
      have := (err_mem c hC x).2
      have := τ.pay_le x.1 (c.play x) y
      push_cast; simp only [Function.comp]; linarith

end Meas

section General

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z]

/-! ### 3. The best that knowing the world can do, and why the critic claims at least that -/

section Best

variable (τ : Task S A Y) (T : Kernel (S × A) Y)

/-- Best mean pay of `h` steps for whoever knows `T`. -/
noncomputable def best : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => ⨆ a, ∫ y, (τ.pay s a y + best h (τ.move s a y)) ∂(T (s, a))

variable {τ T} [IsMarkovKernel T] [Finite A] [Nonempty A] {H : ℕ} {s0 : S} {C : ℝ}

lemma best_mem : ∀ h, Measurable (best τ T h) ∧ ∀ s, 0 ≤ best τ T h s ∧ best τ T h s ≤ h * τ.top
  | 0 => ⟨measurable_const, fun s => by simp [best]⟩
  | h + 1 => by
    obtain ⟨m, b⟩ := best_mem h
    have mm : ∀ a, Measurable fun q : S × Y => τ.pay q.1 a q.2 + best τ T h (τ.move q.1 a q.2) := fun a => by
      have g : Measurable fun q : S × Y => ((q.1, a), q.2) := (measurable_fst.prodMk measurable_const).prodMk measurable_snd
      exact (τ.pay_meas.comp g).add (m.comp (τ.move_meas.comp g))
    have k : ∀ s a, 0 ≤ ∫ y, (τ.pay s a y + best τ T h (τ.move s a y)) ∂(T (s, a)) ∧
        ∫ y, (τ.pay s a y + best τ T h (τ.move s a y)) ∂(T (s, a)) ≤ (h + 1 : ℕ) * τ.top := fun s a =>
      mean_mem' ((mm a).comp (f := fun y => (s, y)) (measurable_const.prodMk measurable_id))
        (fun y => add_nonneg (τ.pay_nonneg _ _ _) (b _).1) fun y => by
          have := (b (τ.move s a y)).2; have := τ.pay_le s a y; simp only [Function.comp]; push_cast; linarith
    refine ⟨Measurable.iSup fun a => ?_, fun s => ⟨Real.iSup_nonneg fun a => (k s a).1, ciSup_le fun a => (k s a).2⟩⟩
    exact ((mm a).stronglyMeasurable.integral_kernel_prod_right' (κ := T.comap (fun s => (s, a)) (measurable_id.prodMk measurable_const))).measurable

lemma best_int (h : ℕ) (s : S) (a : A) : Integrable (fun y => τ.pay s a y + best τ T h (τ.move s a y)) (T (s, a)) := by
  obtain ⟨m, b⟩ := best_mem (τ := τ) (T := T) h
  refine bdd_int ((pay_meas' s a).add (m.comp (move_meas' s a))) (B := τ.top + h * τ.top) fun y => ?_
  rw [abs_of_nonneg (add_nonneg (τ.pay_nonneg _ _ _) (b _).1)]
  exact add_le_add (τ.pay_le _ _ _) (b _).2

lemma best_attained (h : ℕ) (s : S) : ∃ a, best τ T (h + 1) s = ∫ y, (τ.pay s a y + best τ T h (τ.move s a y)) ∂(T (s, a)) := by
  obtain ⟨a, ha⟩ := exists_eq_ciSup_of_finite (f := fun a => ∫ y, (τ.pay s a y + best τ T h (τ.move s a y)) ∂(T (s, a)))
  exact ⟨a, ha.symm⟩

lemma best_le_cap (E : Rounds τ H s0 C) : ∀ h s, E.on h s → best τ T h s ≤ E.cap h s
  | 0, s, _ => E.cap_nonneg 0 s
  | h + 1, s, hs => ciSup_le fun a => by
    have m := (best_mem (τ := τ) (T := T) h)
    exact (mean_mem' ((pay_meas' s a).add (m.1.comp (move_meas' s a))) (fun y => add_nonneg (τ.pay_nonneg _ _ _) (m.2 _).1)
      fun y => (add_le_add_right (best_le_cap E h _ (E.step a y hs)) _).trans (E.cap_step a y hs)).2

lemma chord {η x : ℝ} (hC : 0 < C) (h0 : 0 ≤ x) (h1 : x ≤ C) : Real.exp (-(η * x)) ≤ 1 - x / C * (1 - Real.exp (-(η * C))) := by
  have hc := convexOn_exp.2 (Set.mem_univ (0 : ℝ)) (Set.mem_univ (-(η * C)))
    (show 0 ≤ 1 - x / C from sub_nonneg.2 ((div_le_one hC).2 h1)) (show 0 ≤ x / C from div_nonneg h0 hC.le) (by ring)
  simp only [smul_eq_mul, Real.exp_zero, mul_zero, zero_add, mul_one] at hc
  have e : x / C * -(η * C) = -(η * x) := by field_simp
  rw [e] at hc; linarith

variable {M : Memo S A Y Z} {E : Rounds τ H s0 C}

/-- The claim, seen through an exponential, is on the right side of the truth. `B` is what some plan `g` earns in `T`, or less, and the claim falls
short by at most `u` along that plan; elsewhere it may be anything. `R` is what the episode has paid so far. -/
lemma optimism_exp (c : Claims τ M E) (hC : 0 < C) {z : Z} {K : S → A → ℝ} {η : ℝ} (hη : 0 < η)
    (hK : ∀ s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K s a)) (hb : ∀ s a, K s a ≤ η * M.bonus z s a)
    {B : ℕ → S → ℝ} {g : ℕ → S → A} {u : ℝ} (u0 : 0 ≤ u) (mB : ∀ h, Measurable (B h)) (B0 : ∀ h s, 0 ≤ B h s) (B1 : ∀ h s, B h s ≤ h * τ.top)
    (Bz : ∀ s, B 0 s = 0) (Bc : ∀ h s, E.on h s → B h s ≤ E.cap h s)
    (Bs : ∀ h s, B (h + 1) s ≤ ∫ y, (τ.pay s (g h s) y + B h (τ.move s (g h s) y)) ∂(T (s, g h s)))
    (hl : ∀ h s, E.on (h + 1) s → min (E.cap (h + 1) s) (target τ M c.V z h s (g h s)) ≤ c.V z (h + 1) s + u) :
    ∀ h s R, E.on h s → 0 ≤ R → R + E.cap h s ≤ C →
      Real.exp (-(η * (R + c.V z h s + h * u))) ≤ 1 - (R + B h s) / C * (1 - Real.exp (-(η * C))) := by
  have K0 : 0 ≤ 1 - Real.exp (-(η * C)) := sub_nonneg.2 (Real.exp_le_one_iff.2 (neg_nonpos.2 (mul_pos hη hC).le))
  intro h
  induction h with
  | zero =>
    intro s R hs hR hRC
    have := chord (η := η) hC hR ((le_add_of_nonneg_right (E.cap_nonneg 0 s)).trans hRC)
    simpa [c.V_zero, Bz] using this
  | succ h ih =>
    intro s R hs hR hRC
    have ha := Bs h s
    have hl := hl h s hs
    set a := g h s
    have B' := B0 (h + 1) s
    have hu : 0 ≤ h * u := mul_nonneg (Nat.cast_nonneg h) u0
    rcases min_le_iff.1 hl with hl | hl
    · have hcap := Bc (h + 1) s hs
      refine le_trans (Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left ?_ hη.le))) (chord (η := η) hC (add_nonneg hR B') (by linarith))
      push_cast; linarith
    · set g : Y → ℝ := fun y => τ.pay s a y + c.V z h (τ.move s a y) with hg
      have mg : Measurable g := (pay_meas' s a).add ((V_meas' c z h).comp (move_meas' s a))
      have g0 : ∀ y, 0 ≤ g y := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
      have g1 : ∀ y, g y ≤ τ.top + C := fun y => add_le_add (τ.pay_le _ _ _) (c.V_le _ _ _)
      let f : Y → ℝ := fun y => -(η * (R + h * u + g y))
      have mf : Measurable f := ((mg.const_add _).const_mul η).neg
      have fb : ∀ y, |f y| ≤ η * (R + h * u + (τ.top + C)) := fun y => by
        rw [abs_neg, abs_of_nonneg (mul_nonneg hη.le (by have := g0 y; linarith))]
        exact mul_le_mul_of_nonneg_left (by have := g1 y; linarith) hη.le
      have s1 := hK s a f mf _ fb
      have ig : Integrable g (M.guess (z, (s, a))) := bdd_int mg fun y => by rw [abs_of_nonneg (g0 y)]; exact g1 y
      have e1 : ∫ y, f y ∂(M.guess (z, (s, a))) = -(η * (R + h * u + ∫ y, g y ∂(M.guess (z, (s, a))))) := by
        simp only [f]
        rw [integral_neg, integral_const_mul, integral_add (integrable_const _) ig]; simp
      have f0 : ∀ y, f y ≤ 0 := fun y => neg_nonpos.2 (mul_nonneg hη.le (by have := g0 y; linarith))
      have pos : 0 < ∫ y, Real.exp (f y) ∂(T (s, a)) :=
        (Real.exp_pos _).trans_le (mean_mem' mf.exp (fun y => Real.exp_le_exp.2 (abs_le.1 (fb y)).1) fun y => Real.exp_le_one_iff.2 (f0 y)).1
      have ie : Integrable (fun y => Real.exp (f y)) (T (s, a)) := bdd_int mf.exp (B := 1) fun y => by
        rw [abs_of_pos (Real.exp_pos _)]; exact Real.exp_le_one_iff.2 (f0 y)
      have s2 : -(η * (R + c.V z (h + 1) s + (h + 1 : ℕ) * u)) ≤ Real.log (∫ y, Real.exp (f y) ∂(T (s, a))) := by
        have h1 := hb s a
        have h2 : target τ M c.V z h s a = ∫ y, g y ∂(M.guess (z, (s, a))) + M.bonus z s a := rfl
        rw [h2] at hl; rw [e1] at s1
        have h3 := mul_le_mul_of_nonneg_left hl hη.le
        push_cast; linarith
      have s3 := (Real.exp_le_exp.2 s2).trans_eq (Real.exp_log pos)
      have ib : Integrable (fun y => τ.pay s a y + B h (τ.move s a y)) (T (s, a)) := by
        refine bdd_int ((pay_meas' s a).add ((mB h).comp (move_meas' s a))) (B := τ.top + h * τ.top) fun y => ?_
        rw [abs_of_nonneg (add_nonneg (τ.pay_nonneg _ _ _) (B0 h _))]
        exact add_le_add (τ.pay_le _ _ _) (B1 h _)
      have i6 : Integrable (fun y => R + (τ.pay s a y + B h (τ.move s a y))) (T (s, a)) := (integrable_const R).add ib
      have i5 : Integrable (fun y => (R + (τ.pay s a y + B h (τ.move s a y))) / C * (1 - Real.exp (-(η * C)))) (T (s, a)) :=
        (i6.div_const C).mul_const _
      have i2 : Integrable (fun y => 1 - (R + (τ.pay s a y + B h (τ.move s a y))) / C * (1 - Real.exp (-(η * C)))) (T (s, a)) :=
        (integrable_const _).sub i5
      refine s3.trans ((integral_mono ie i2 fun y => ?_).trans ?_)
      · have := ih (τ.move s a y) (R + τ.pay s a y) (E.step a y hs) (add_nonneg hR (τ.pay_nonneg _ _ _)) (by
          have := E.cap_step a y hs; linarith)
        have e : f y = -(η * (R + τ.pay s a y + c.V z h (τ.move s a y) + h * u)) := by simp only [f, hg]; ring
        dsimp only; rw [e, ← add_assoc]; exact this
      · rw [integral_sub (integrable_const _) i5, integral_mul_const, integral_div, integral_add (integrable_const R) ib]
        simp only [integral_const, probReal_univ, one_smul]
        exact sub_le_sub_left (mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_right (add_le_add_right ha R) hC.le) K0) _

/-- **Optimism along a plan**, in the world the agent is in, whatever the memory believes, at a price paid once per episode. -/
theorem optimism_along (c : Claims τ M E) (hC : 0 < C) {z : Z} {K : S → A → ℝ} {η : ℝ} (hη : 0 < η)
    (hK : ∀ s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K s a)) (hb : ∀ s a, K s a ≤ η * M.bonus z s a)
    {B : ℕ → S → ℝ} {g : ℕ → S → A} {u : ℝ} (u0 : 0 ≤ u) (mB : ∀ h, Measurable (B h)) (B0 : ∀ h s, 0 ≤ B h s) (B1 : ∀ h s, B h s ≤ h * τ.top)
    (Bz : ∀ s, B 0 s = 0) (Bc : ∀ h s, E.on h s → B h s ≤ E.cap h s)
    (Bs : ∀ h s, B (h + 1) s ≤ ∫ y, (τ.pay s (g h s) y + B h (τ.move s (g h s) y)) ∂(T (s, g h s)))
    (hl : ∀ h s, E.on (h + 1) s → min (E.cap (h + 1) s) (target τ M c.V z h s (g h s)) ≤ c.V z (h + 1) s + u) :
    B H s0 ≤ c.V z H s0 + H * u + η * (C ^ 2 / 8) := by
  have h1 := optimism_exp (T := T) c hC hη hK hb u0 mB B0 B1 Bz Bc Bs hl H s0 0 E.start le_rfl (by rw [zero_add]; exact E.cap_le E.start)
  have hcap := (Bc H s0 E.start).trans (E.cap_le E.start)
  rw [zero_add, zero_add] at h1
  have h2 := h1.trans (DensityModel.coin_le (div_nonneg (B0 H s0) hC.le) ((div_le_one hC).2 hcap) (η * C))
  have h3 := Real.exp_le_exp.1 h2
  have e : B H s0 / C * (η * C) = η * B H s0 := by field_simp
  rw [e] at h3
  refine le_of_mul_le_mul_left ?_ hη
  linarith [show (η * C) ^ 2 / 8 = η * (η * (C ^ 2 / 8)) by ring]

/-- **Optimism**, for a critic whose shortfall is bounded everywhere. -/
theorem optimism (c : Critic τ M E) (hC : 0 < C) {z : Z} {K : S → A → ℝ} {η : ℝ} (hη : 0 < η)
    (hK : ∀ s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K s a)) (hb : ∀ s a, K s a ≤ η * M.bonus z s a) :
    best τ T H s0 ≤ c.V z H s0 + H * c.under z + η * (C ^ 2 / 8) := by
  choose g hg using fun h s => best_attained (τ := τ) (T := T) h s
  have bm := best_mem (τ := τ) (T := T)
  exact optimism_along (T := T) c.toClaims hC hη hK hb (g := g) (c.under_nonneg z) (fun h => (bm h).1) (fun h s => ((bm h).2 s).1)
    (fun h s => ((bm h).2 s).2) (fun _ => rfl) (best_le_cap E) (fun h s => (hg h s).le) fun h s hs => c.low z _ hs

/-! #### Only one path has to be right -/

section Path

/-- What the plan `g` earns in `T` in `h` steps. -/
noncomputable def worth (τ : Task S A Y) (T : Kernel (S × A) Y) (g : ℕ → S → A) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => ∫ y, (τ.pay s (g h s) y + worth τ T g h (τ.move s (g h s) y)) ∂(T (s, g h s))

/-- How far the critic falls short of its own target at the action `g` takes. -/
noncomputable def Claims.miss (c : Claims τ M E) (g : ℕ → S → A) (z : Z) (h : ℕ) (s : S) : ℝ :=
  max 0 (min C (min (E.cap (h + 1) s) (target τ M c.V z h s (g h s))) - c.V z (h + 1) s)

/-- `miss`, added up along the path of `g` through the world the frozen memory predicts, `h` steps from the end. -/
noncomputable def Claims.short (c : Claims τ M E) (g : ℕ → S → A) (z : Z) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => c.miss g z h s + ∫ y, c.short g z h (τ.move s (g h s) y) ∂(M.guess (z, (s, g h s)))

/-- The plan `g` valued without error for the frozen memory, bonus included, clipped as the critic is. -/
noncomputable def planned (M : Memo S A Y Z) (E : Rounds τ H s0 C) (g : ℕ → S → A) (z : Z) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => min C (min (E.cap (h + 1) s) (∫ y, (τ.pay s (g h s) y + planned M E g z h (τ.move s (g h s) y)) ∂(M.guess (z, (s, g h s)))
      + M.bonus z s (g h s)))

variable {g : ℕ → S → A} (hg : ∀ h, Measurable (g h))

include hg in
lemma worth_mem : ∀ h, Measurable (worth τ T g h) ∧ ∀ s, 0 ≤ worth τ T g h s ∧ worth τ T g h s ≤ h * τ.top
  | 0 => ⟨measurable_const, fun s => by simp [worth]⟩
  | h + 1 => by
    obtain ⟨m, b⟩ := worth_mem h
    have q : Measurable fun q : S × Y => ((q.1, g h q.1), q.2) := (measurable_fst.prodMk ((hg h).comp measurable_fst)).prodMk measurable_snd
    have mm : Measurable fun q : S × Y => τ.pay q.1 (g h q.1) q.2 + worth τ T g h (τ.move q.1 (g h q.1) q.2) :=
      (τ.pay_meas.comp q).add (m.comp (τ.move_meas.comp q))
    refine ⟨(mm.stronglyMeasurable.integral_kernel_prod_right' (κ := T.comap (fun s => (s, g h s)) (measurable_id.prodMk (hg h)))).measurable,
      fun s => mean_mem' (mm.comp (f := fun y => (s, y)) (measurable_const.prodMk measurable_id))
        (fun y => add_nonneg (τ.pay_nonneg _ _ _) (b _).1) fun y => ?_⟩
    have := (b (τ.move s (g h s) y)).2; have := τ.pay_le s (g h s) y; simp only [Function.comp]; push_cast; linarith

include hg in
lemma worth_le_cap (E : Rounds τ H s0 C) : ∀ h s, E.on h s → worth τ T g h s ≤ E.cap h s
  | 0, s, _ => E.cap_nonneg 0 s
  | h + 1, s, hs => by
    have m := worth_mem (τ := τ) (T := T) hg h
    exact (mean_mem' ((pay_meas' s _).add (m.1.comp (move_meas' s _))) (fun y => add_nonneg (τ.pay_nonneg _ _ _) (m.2 _).1)
      fun y => (add_le_add_right (worth_le_cap E h _ (E.step _ y hs)) _).trans (E.cap_step _ y hs)).2

include hg in
lemma planned_meas (hcap : ∀ h, Measurable (E.cap h)) : ∀ h, Measurable fun p : Z × S => planned M E g p.1 h p.2
  | 0 => measurable_const
  | h + 1 => by
    have ih := planned_meas hcap h
    have q : Measurable fun q : (Z × S) × Y => ((q.1.2, g h q.1.2), q.2) :=
      (measurable_fst.snd.prodMk ((hg h).comp measurable_fst.snd)).prodMk measurable_snd
    have k : Measurable fun p : Z × S => (p.1, (p.2, g h p.2)) := measurable_fst.prodMk (measurable_snd.prodMk ((hg h).comp measurable_snd))
    have m : StronglyMeasurable fun q : (Z × S) × Y => τ.pay q.1.2 (g h q.1.2) q.2 + planned M E g q.1.1 h (τ.move q.1.2 (g h q.1.2) q.2) :=
      ((τ.pay_meas.comp q).add (ih.comp (measurable_fst.fst.prodMk (τ.move_meas.comp q)))).stronglyMeasurable
    exact measurable_const.min (((hcap (h + 1)).comp measurable_snd).min
      ((m.integral_kernel_prod_right' (κ := M.guess.comap _ k)).measurable.add (M.bonus_meas.comp k)))

lemma planned_nonneg (hC : 0 ≤ C) (z : Z) : ∀ h s, 0 ≤ planned M E g z h s
  | 0, _ => le_rfl
  | h + 1, s => le_min hC (le_min (E.cap_nonneg _ _) (add_nonneg
      (integral_nonneg fun _ => add_nonneg (τ.pay_nonneg _ _ _) (planned_nonneg hC z h _)) (M.bonus_nonneg _ _ _)))

/-- `g` valued without error is itself a set of claims, that fall short nowhere on the path of `g`. -/
noncomputable def plannedClaims (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h)) : Claims τ M E where
  V := planned M E g
  act _ := g
  V_meas := planned_meas hg hcap
  act_meas h := (hg h).comp measurable_snd
  V_zero _ _ := rfl
  V_nonneg := planned_nonneg hC
  V_le z h s := by cases h with
    | zero => exact hC
    | succ h => exact min_le_left _ _
  V_cap z {h s} _ := by cases h with
    | zero => exact E.cap_nonneg _ _
    | succ h => exact (min_le_right _ _).trans (min_le_left _ _)
  under _ := 0
  under_meas := measurable_const
  under_nonneg _ := le_rfl
  under_le _ := hC

lemma miss_mem (c : Claims τ M E) (hC : 0 ≤ C) (z : Z) (h : ℕ) (s : S) : 0 ≤ c.miss g z h s ∧ c.miss g z h s ≤ C :=
  ⟨le_max_left _ _, max_le hC (by have := c.V_nonneg z (h + 1) s; have := min_le_left C (min (E.cap (h + 1) s) (target τ M c.V z h s (g h s))); linarith)⟩

include hg in
lemma short_mem (c : Claims τ M E) (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h)) :
    ∀ h, (Measurable fun p : Z × S => c.short g p.1 h p.2) ∧ ∀ z s, 0 ≤ c.short g z h s ∧ c.short g z h s ≤ h * C
  | 0 => ⟨measurable_const, fun z s => by simp [Claims.short]⟩
  | h + 1 => by
    obtain ⟨ih, b⟩ := short_mem c hC hcap h
    have q : Measurable fun q : (Z × S) × Y => ((q.1.2, g h q.1.2), q.2) :=
      (measurable_fst.snd.prodMk ((hg h).comp measurable_fst.snd)).prodMk measurable_snd
    have k : Measurable fun p : Z × S => (p.1, (p.2, g h p.2)) := measurable_fst.prodMk (measurable_snd.prodMk ((hg h).comp measurable_snd))
    have m : Measurable fun q : (Z × S) × Y => c.short g q.1.1 h (τ.move q.1.2 (g h q.1.2) q.2) :=
      ih.comp (measurable_fst.fst.prodMk (τ.move_meas.comp q))
    have t := (target_meas (τ := τ) (M := M) c.V c.V_meas h).comp k
    have mm : Measurable fun p : Z × S => c.miss g p.1 h p.2 :=
      measurable_const.max ((measurable_const.min (((hcap (h + 1)).comp measurable_snd).min t)).sub (c.V_meas (h + 1)))
    refine ⟨mm.add (m.stronglyMeasurable.integral_kernel_prod_right' (κ := M.guess.comap _ k)).measurable, fun z s => ?_⟩
    have h1 := miss_mem (g := g) c hC z h s
    have h2 := mean_mem' (μ := M.guess (z, (s, g h s))) (m.comp (f := fun y => ((z, s), y)) (measurable_const.prodMk measurable_id))
      (fun y => (b _ _).1) fun y => (b _ _).2
    simp only [Function.comp] at h2
    unfold Claims.short; push_cast; constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]

include hg in
/-- The critic is at most `short` below the plan valued without error. The bonuses are the same on both sides and cancel. -/
lemma planned_le (c : Claims τ M E) (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h)) (z : Z) :
    ∀ h s, planned M E g z h s ≤ c.V z h s + c.short g z h s
  | 0, s => by simp [planned, Claims.short, c.V_zero]
  | h + 1, s => by
    have ih := planned_le c hC hcap z h
    set a := g h s with ha
    have sm := short_mem hg c hC hcap h
    have ms : Measurable fun y => c.short g z h (τ.move s a y) := sm.1.comp (f := fun y => (z, τ.move s a y)) (measurable_const.prodMk (move_meas' s a))
    have mp : Measurable fun y => planned M E g z h (τ.move s a y) :=
      (planned_meas hg hcap h).comp (f := fun y => (z, τ.move s a y)) (measurable_const.prodMk (move_meas' s a))
    have iS : Integrable (fun y => c.short g z h (τ.move s a y)) (M.guess (z, (s, a))) := bdd_int ms fun y => by
      rw [abs_of_nonneg (sm.2 _ _).1]; exact (sm.2 _ _).2
    have iY : Integrable (τ.pay s a) (M.guess (z, (s, a))) := bdd_int (pay_meas' s a) fun y => by
      rw [abs_of_nonneg (τ.pay_nonneg _ _ _)]; exact τ.pay_le _ _ _
    have iV : Integrable (fun y => c.V z h (τ.move s a y)) (M.guess (z, (s, a))) := bdd_int ((V_meas' c z h).comp (move_meas' s a)) fun y => by
      rw [abs_of_nonneg (c.V_nonneg _ _ _)]; exact c.V_le _ _ _
    have iW : Integrable (fun y => planned M E g z h (τ.move s a y)) (M.guess (z, (s, a))) := bdd_int mp (B := C + h * C) fun y => by
      rw [abs_of_nonneg (planned_nonneg hC z h _)]
      exact (ih _).trans (add_le_add (c.V_le _ _ _) (sm.2 _ _).2)
    have h1 : ∫ y, (τ.pay s a y + planned M E g z h (τ.move s a y)) ∂(M.guess (z, (s, a))) + M.bonus z s a ≤
        target τ M c.V z h s a + ∫ y, c.short g z h (τ.move s a y) ∂(M.guess (z, (s, a))) := by
      have := integral_mono (iY.add iW) ((iY.add iV).add iS) fun y => by have := ih (τ.move s a y); simp only [Pi.add_apply]; linarith
      rw [integral_add' (iY.add iV) iS] at this
      simp only [Pi.add_apply] at this
      unfold target; linarith
    have h2 : 0 ≤ ∫ y, c.short g z h (τ.move s a y) ∂(M.guess (z, (s, a))) := integral_nonneg fun y => (sm.2 _ _).1
    have h3 : min C (min (E.cap (h + 1) s) (target τ M c.V z h s a)) - c.V z (h + 1) s ≤ c.miss g z h s := le_max_right _ _
    unfold planned Claims.short
    rw [← ha]
    generalize ∫ y, c.short g z h (τ.move s a y) ∂(M.guess (z, (s, a))) = I at h1 h2 ⊢
    generalize ∫ y, (τ.pay s a y + planned M E g z h (τ.move s a y)) ∂(M.guess (z, (s, a))) + M.bonus z s a = W at h1 ⊢
    have h4 : min C (min (E.cap (h + 1) s) W) ≤ min C (min (E.cap (h + 1) s) (target τ M c.V z h s a)) + I := by
      rw [← min_add_add_right, ← min_add_add_right]
      exact min_le_min (by linarith) (min_le_min (by linarith) h1)
    linarith

include hg in
/-- **Optimism along one path.** The critic may be wrong anywhere. What it claims at the start falls below what the plan `g` earns in the true
world by at most the shortfall summed along the path of `g`, and the memory's price. -/
theorem optimism_path (c : Claims τ M E) (hC : 0 < C) (hcap : ∀ h, Measurable (E.cap h)) {z : Z} {K : S → A → ℝ} {η : ℝ} (hη : 0 < η)
    (hK : ∀ s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K s a)) (hb : ∀ s a, K s a ≤ η * M.bonus z s a) :
    worth τ T g H s0 ≤ c.V z H s0 + c.short g z H s0 + η * (C ^ 2 / 8) := by
  have wm := worth_mem (τ := τ) (T := T) hg
  have h := optimism_along (T := T) (plannedClaims (M := M) (E := E) hg hC.le hcap) hC (z := z) hη hK hb (g := g) (u := 0) le_rfl
    (fun h => (wm h).1) (fun h s => ((wm h).2 s).1) (fun h s => ((wm h).2 s).2) (fun _ => rfl) (worth_le_cap hg E) (fun _ _ => le_rfl)
    fun h s hs => by
      rw [add_zero]
      exact le_min ((min_le_left _ _).trans (E.cap_le hs)) le_rfl
  have h2 := planned_le (M := M) (E := E) hg c hC.le hcap z H s0
  change worth τ T g H s0 ≤ planned M E g z H s0 + H * 0 + _ at h
  linarith

/-- The same claims, charged for their shortfall along the path of `g`, spread over the `H` steps of the episode. -/
noncomputable def Claims.along (c : Claims τ M E) (hg : ∀ h, Measurable (g h)) (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h)) : Claims τ M E :=
  { c with
    under := fun z => c.short g z H s0 / H
    under_meas := ((short_mem hg c hC hcap H).1.comp (f := fun z => (z, s0)) (measurable_id.prodMk measurable_const)).div_const _
    under_nonneg := fun z => div_nonneg ((short_mem hg c hC hcap H).2 z s0).1 (Nat.cast_nonneg H)
    under_le := fun z => div_le_of_le_mul₀ (Nat.cast_nonneg H) hC (by rw [mul_comm]; exact ((short_mem hg c hC hcap H).2 z s0).2) }

/-- Some plan earns the best there is. -/
lemma exists_best_plan [MeasurableSingletonClass A] : ∃ g : ℕ → S → A, (∀ h, Measurable (g h)) ∧ ∀ h s, worth τ T g h s = best τ T h s := by
  have bm := best_mem (τ := τ) (T := T)
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun h s a => ∫ y, (τ.pay s a y + best τ T h (τ.move s a y)) ∂(T (s, a))) fun h a => by
    have q : Measurable fun q : S × Y => ((q.1, a), q.2) := (measurable_fst.prodMk measurable_const).prodMk measurable_snd
    exact (((τ.pay_meas.comp q).add ((bm h).1.comp (τ.move_meas.comp q))).stronglyMeasurable.integral_kernel_prod_right'
      (κ := T.comap (fun s => (s, a)) (measurable_id.prodMk measurable_const))).measurable
  refine ⟨g, fun h => hg.meas h, fun h => ?_⟩
  induction h with
  | zero => intro s; rfl
  | succ h ih =>
    intro s
    unfold worth best
    simp only [ih]
    exact le_antisymm (le_ciSup (f := fun a => ∫ y, (τ.pay s a y + best τ T h (τ.move s a y)) ∂(T (s, a))) (Set.finite_range _).bddAbove (g h s))
      (ciSup_le fun a => hg.le h s a)

end Path

end Best

/-! ### 4. The agent's life in one world -/

/-- What ties a memory to one world `T`: how wrong it is (`e`), what a step teaches (`gain`), how much there is to learn (`room`). -/
structure Ledger (M : Memo S A Y Z) (T : Kernel (S × A) Y) (κ k ℓ : ℝ) where
  e : Z → ℝ
  e_pos : ∀ z, 0 < e z
  K : Z → S → A → ℝ
  stand : ∀ z s a, Stand (M.guess (z, (s, a))) (T (s, a)) (K z s a)
  cost : ∀ z s a, κ * K z s a ≤ e z * M.bonus z s a
  gain : Z → S → A → ℝ
  gain_nonneg : ∀ z s a, 0 ≤ gain z s a
  room : ℕ → Z → ℝ
  room_meas : ∀ n, Measurable (room n)
  room_nonneg : ∀ n z, 0 ≤ room n z
  room_step : ∀ n z s a y, room n (M.upd z s a y) + gain z s a ≤ room (n + 1) z
  Older : Z → Z → Prop
  older_refl : ∀ z, Older z z
  older_step : ∀ {z z'} s a y, Older z z' → Older z (M.upd z' s a y)
  spent : Z → Z → ℝ
  spent_self : ∀ z, spent z z = 0
  spent_step : ∀ z z' s a y, spent z (M.upd z' s a y) = spent z z' + gain z' s a
  price : ∀ {z z'} s a, Older z z' → spent z z' + gain z' s a < ℓ → M.bonus z s a ≤ k * gain z' s a

section Life

variable {τ : Task S A Y} {M : Memo S A Y Z} {H : ℕ} {s0 : S} {C κ k ℓ : ℝ} {E : Rounds τ H s0 C} {T : Kernel (S × A) Y}

/-- A running bound on the errors `e` the memory has at the starts of the episodes to come. -/
structure Tally (c : Claims τ M E) (L : Ledger M T κ k ℓ) where
  acc : ℕ → Full S Z → ℝ
  nonneg : ∀ n x, 0 ≤ acc n x
  int : ∀ n x, Integrable (fun y => acc n (next τ M H x (c.play x) y)) (T (x.1, c.play x))
  step : ∀ n x, (if x.2.2.2 = H then L.e x.2.1 else 0) + ∫ y, acc n (next τ M H x (c.play x) y) ∂(T (x.1, c.play x)) ≤ acc (n + 1) x

variable {c : Claims τ M E} {L : Ledger M T κ k ℓ}

/-- Everything a life of `n` more steps can still draw on: its own pay, critic errors, memory errors, and information. -/
noncomputable def purse (B : Tally c L) (n : ℕ) (x : Full S Z) : ℝ :=
  c.sum T n x + C ^ 2 / (6 * κ) * B.acc n x + (18 * k + C / ℓ) * L.room n x.2.1

variable [IsMarkovKernel T] (B : Tally c L) (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ)

lemma next_live (x : Full S Z) (a : A) (y : Y) : (next τ M H x a y).2.1 = M.upd x.2.1 x.1 a y := by unfold next; split_ifs <;> rfl

include hC in
lemma sum_int (n : ℕ) (x : Full S Z) : Integrable (fun y => c.sum T n (next τ M H x (c.play x) y)) (T (x.1, c.play x)) := by
  obtain ⟨m, b⟩ := sum_mem c T hC.le n
  have h : Measurable fun y => c.sum T n (next τ M H x (c.play x) y) := m.comp (next_meas' x (c.play x))
  exact bdd_int h fun y => by rw [abs_of_nonneg (b _).1]; exact (b _).2

include L in
lemma room_int (n : ℕ) (x : Full S Z) : Integrable (fun y => L.room n (next τ M H x (c.play x) y).2.1) (T (x.1, c.play x)) := by
  have h : Measurable fun y => L.room n (next τ M H x (c.play x) y).2.1 := (L.room_meas n).comp (next_meas' (τ := τ) (M := M) (H := H) x (c.play x)).snd.fst
  refine bdd_int h (B := L.room (n + 1) x.2.1) fun y => ?_
  rw [abs_of_nonneg (L.room_nonneg _ _), next_live]
  have := L.room_step n x.2.1 x.1 (c.play x) y; have := L.gain_nonneg x.2.1 x.1 (c.play x); linarith

lemma pay_int (s : S) (a : A) : Integrable (τ.pay s a) (T (s, a)) := bdd_int (pay_meas' _ _) fun y => by
  rw [abs_of_nonneg (τ.pay_nonneg _ _ _)]; exact τ.pay_le _ _ _

include hC in
lemma purse_int (n : ℕ) (x : Full S Z) : Integrable (fun y => purse B n (next τ M H x (c.play x) y)) (T (x.1, c.play x)) :=
  ((sum_int hC n x).add ((B.int n x).const_mul _)).add ((room_int (L := L) n x).const_mul _)

include hC hκ hk hℓ in
/-- One step of life takes from the purse its pay, the critic's error, the memory's error if an episode starts, and what was learned. -/
lemma purse_step (n : ℕ) (x : Full S Z) :
    ∫ y, (τ.pay x.1 (c.play x) y + purse B n (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) + c.err x
      + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0) + (18 * k + C / ℓ) * L.gain x.2.1 x.1 (c.play x) ≤ purse B (n + 1) x := by
  have lam0 : 0 ≤ 18 * k + C / ℓ := by positivity
  have ip := pay_int (τ := τ) (T := T) x.1 (c.play x)
  have i3 : Integrable (fun y => τ.pay x.1 (c.play x) y + c.err x + c.sum T n (next τ M H x (c.play x) y)) (T (x.1, c.play x)) :=
    (ip.add (integrable_const _)).add (sum_int hC n x)
  have i4 : Integrable (fun y => C ^ 2 / (6 * κ) * B.acc n (next τ M H x (c.play x) y)) (T (x.1, c.play x)) := (B.int n x).const_mul _
  have i34 : Integrable (fun y => (τ.pay x.1 (c.play x) y + c.err x + c.sum T n (next τ M H x (c.play x) y))
      + C ^ 2 / (6 * κ) * B.acc n (next τ M H x (c.play x) y)) (T (x.1, c.play x)) := i3.add i4
  have key : ∫ y, (τ.pay x.1 (c.play x) y + purse B n (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) ≤
      ∫ y, ((τ.pay x.1 (c.play x) y + c.err x + c.sum T n (next τ M H x (c.play x) y)) + C ^ 2 / (6 * κ) * B.acc n (next τ M H x (c.play x) y)
        + (-c.err x + (18 * k + C / ℓ) * (L.room (n + 1) x.2.1 - L.gain x.2.1 x.1 (c.play x)))) ∂(T (x.1, c.play x)) := by
    refine integral_mono (ip.add (purse_int B hC n x)) (i34.add (integrable_const _)) fun y => ?_
    have := mul_le_mul_of_nonneg_left (le_sub_iff_add_le.2 (L.room_step n x.2.1 x.1 (c.play x) y)) lam0
    dsimp only; unfold purse; rw [next_live]; linarith
  rw [integral_add i34 (integrable_const _), integral_add i3 i4, integral_const_mul] at key
  have h2 := mul_le_mul_of_nonneg_left (B.step n x) (show 0 ≤ C ^ 2 / (6 * κ) by positivity)
  have e2 : c.sum T (n + 1) x = ∫ y, (τ.pay x.1 (c.play x) y + c.err x + c.sum T n (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) := rfl
  have e3 : purse B (n + 1) x = c.sum T (n + 1) x + C ^ 2 / (6 * κ) * B.acc (n + 1) x + (18 * k + C / ℓ) * L.room (n + 1) x.2.1 := rfl
  simp only [integral_const, probReal_univ, one_smul] at key
  rw [e3, e2]; linarith

variable {b : ℝ}

/-- An episode starts: the state is `s0`, the frozen memory is the live one, the clock is full. -/
def Fresh (H : ℕ) (s0 : S) (x : Full S Z) : Prop := x.1 = s0 ∧ x.2.2.1 = x.2.1 ∧ x.2.2.2 = H

/-- With `q` whole episodes to come after this one, the purse holds at least `q` times `b`. -/
def Holds (B : Tally c L) (b : ℝ) (q : ℕ) : Prop := ∀ x, Fresh H s0 x → q * b ≤ purse B (q * H) x

lemma next_last (E : Rounds τ H s0 C) {x : Full S Z} (h : x.2.2.2 = 1) (hs : E.on 1 x.1) (a : A) (y : Y) :
    Fresh H s0 (next τ M H x a y) := by
  unfold next; rw [ite_eq_left h.le]; exact ⟨E.reset (E.step a y hs), rfl, rfl⟩

lemma next_more {x : Full S Z} {j : ℕ} (h : x.2.2.2 = j + 2) (a : A) (y : Y) :
    next τ M H x a y = (τ.move x.1 a y, M.upd x.2.1 x.1 a y, x.2.2.1, j + 1) := by
  unfold next; rw [ite_eq_right (by omega), h]; rfl

include hC hκ hk hℓ in
/-- Whatever happens in the rest of an episode, the episodes after it are still paid for. -/
lemma purse_floor {q : ℕ} (hq : Holds (H := H) (s0 := s0) B b q) : ∀ j x, x.2.2.2 = j + 1 → E.on (j + 1) x.1 →
    q * b + (j + 1 : ℕ) * c.under x.2.2.1 + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0)
      + (18 * k + C / ℓ) * L.gain x.2.1 x.1 (c.play x) ≤ purse B (q * H + (j + 1)) x := by
  intro j
  induction j with
  | zero =>
    intro x hx hs
    refine le_trans ?_ (purse_step B hC hκ hk hℓ (q * H) x)
    have h1 : q * b ≤ ∫ y, (τ.pay x.1 (c.play x) y + purse B (q * H) (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) := by
      have := integral_mono (integrable_const (q * b)) ((pay_int x.1 (c.play x)).add (purse_int B hC (q * H) x)) fun y =>
        (hq _ (next_last E hx hs (c.play x) y)).trans (le_add_of_nonneg_left (τ.pay_nonneg _ _ _))
      simpa using this
    have h2 := (over_mem c hC.le x.2.2.1 (x.2.2.2 - 1) x.1).1
    unfold Claims.err; push_cast; linarith
  | succ j ih =>
    intro x hx hs
    refine le_trans ?_ (purse_step B hC hκ hk hℓ (q * H + (j + 1)) x)
    have h1 : q * b + (j + 1 : ℕ) * c.under x.2.2.1 ≤
        ∫ y, (τ.pay x.1 (c.play x) y + purse B (q * H + (j + 1)) (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) := by
      have := integral_mono (integrable_const (q * b + (j + 1 : ℕ) * c.under x.2.2.1))
        ((pay_int x.1 (c.play x)).add (purse_int B hC (q * H + (j + 1)) x)) fun y => by
          have h := ih (next τ M H x (c.play x) y) (by rw [next_more hx]) (by rw [next_more hx]; exact E.step _ y hs)
          have a0 : 0 ≤ C ^ 2 / (6 * κ) * (if (next τ M H x (c.play x) y).2.2.2 = H then L.e (next τ M H x (c.play x) y).2.1 else 0) :=
            mul_nonneg (by positivity) (by split_ifs; exacts [(L.e_pos _).le, le_rfl])
          have a1 := mul_nonneg (show 0 ≤ 18 * k + C / ℓ by positivity)
            (L.gain_nonneg (next τ M H x (c.play x) y).2.1 (next τ M H x (c.play x) y).1 (c.play (next τ M H x (c.play x) y)))
          have a2 := τ.pay_nonneg x.1 (c.play x) y
          have a3 : (next τ M H x (c.play x) y).2.2.1 = x.2.2.1 := by rw [next_more hx]
          rw [a3] at h
          simp only [Pi.add_apply]; linarith
      simpa using this
    have h2 := (over_mem c hC.le x.2.2.1 (x.2.2.2 - 1) x.1).1
    unfold Claims.err; push_cast at h1 ⊢; linarith

include hC hκ hk hℓ in
/-- One step of `claim`: what is known of the next state, for every outcome, gives the claim here. -/
lemma claim_step {q : ℕ} (hq : Holds (H := H) (s0 := s0) B b q) {z : Z} {η : ℝ} (hη : η = L.e z / (6 * κ)) (hηC : η * C ≤ 1) {j : ℕ} {x : Full S Z}
    {R : ℝ} (hx : x.2.2.2 = j + 1) (hs : E.on (j + 1) x.1) (hz : x.2.2.1 = z) (ho : L.Older z x.2.1) (hR : 0 ≤ R)
    (hRC : R + E.cap (j + 1) x.1 ≤ C)
    (hn : L.spent z x.2.1 + L.gain x.2.1 x.1 (c.play x) < ℓ → ∀ y,
      bent η C (R + (τ.pay x.1 (c.play x) y + c.V z j (τ.move x.1 (c.play x) y))) + j * c.under z + q * b
        ≤ R + τ.pay x.1 (c.play x) y + η * C ^ 2 / 4 + purse B (q * H + j) (next τ M H x (c.play x) y)
          + C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 (c.play x))) :
    bent η C (R + c.V z (j + 1) x.1) + (j + 1 : ℕ) * c.under z + q * b
        + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0)
      ≤ R + η * C ^ 2 / 4 + purse B (q * H + (j + 1)) x + C / ℓ * L.spent z x.2.1 := by
  have ez := L.e_pos z
  have η0 : 0 < η := by rw [hη]; positivity
  have V0 := c.V_nonneg z (j + 1) x.1
  have V1 := c.V_cap z hs
  have k0 := L.gain_nonneg x.2.1 x.1 (c.play x)
  by_cases hg : L.spent z x.2.1 + L.gain x.2.1 x.1 (c.play x) < ℓ
  · have ha : c.play x = c.act z j x.1 := by unfold Claims.play; rw [hz, hx]; rfl
    set a := c.play x with hadef
    set P := M.guess (z, (x.1, a))
    let F : Y → ℝ := fun y => R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y))
    have mg : Measurable fun y => τ.pay x.1 a y + c.V z j (τ.move x.1 a y) := (pay_meas' _ _).add ((V_meas' c z j).comp (move_meas' _ _))
    have mF : Measurable F := mg.const_add R
    have g0 : ∀ y, 0 ≤ τ.pay x.1 a y + c.V z j (τ.move x.1 a y) := fun y => add_nonneg (τ.pay_nonneg _ _ _) (c.V_nonneg _ _ _)
    have F0 : ∀ y, 0 ≤ F y := fun y => add_nonneg hR (g0 y)
    have F1 : ∀ y, F y ≤ C := fun y => by
      have h1 := c.V_cap z (E.step a y hs); have h2 := E.cap_step a y hs
      change R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ≤ C; linarith
    have ig : Integrable (fun y => τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) P := bdd_int mg (B := C) fun y => by
      rw [abs_of_nonneg (g0 y)]; have := F1 y; change R + (_ + _) ≤ C at this; linarith
    have eF : ∫ y, F y ∂P = R + ∫ y, (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ∂P := by
      simp only [F]; rw [integral_add (integrable_const _) ig]; simp
    have ov : c.V z (j + 1) x.1 ≤ ∫ y, (τ.pay x.1 a y + c.V z j (τ.move x.1 a y)) ∂P + M.bonus z x.1 a + c.over z j x.1 := by
      have : c.V z (j + 1) x.1 - target τ M c.V z j x.1 (c.act z j x.1) ≤ c.over z j x.1 := le_max_right _ _
      rw [← ha] at this; unfold target at this; linarith
    have o0 := (over_mem c hC.le z j x.1).1
    have b0 := M.bonus_nonneg z x.1 a
    have m1 := mean_mem' (μ := P) mF F0 F1
    have s1 := bent_mono η0.le hηC (add_nonneg hR V0) (by linarith) m1.1 m1.2 (d := M.bonus z x.1 a + c.over z j x.1) (add_nonneg b0 o0)
      (by rw [eF]; linarith)
    have s2 := bent_swap (L.stand z x.1 a) η0 hηC mF F0 F1
    have ip := pay_int (τ := τ) (T := T) x.1 a
    have iS : Integrable (fun y => τ.pay x.1 a y + purse B (q * H + j) (next τ M H x a y)) (T (x.1, a)) := ip.add (purse_int B hC _ x)
    have mb : Measurable fun y => bent η C (F y) := mF.add (((mF.sub_const _).pow_const 2).const_mul η)
    have ib : Integrable (fun y => bent η C (F y)) (T (x.1, a)) := bdd_int mb (B := C + η * C ^ 2 / 4) fun y => by
      rw [abs_of_nonneg ((F0 y).trans (le_bent η0.le _))]
      exact (bent_le η0.le (F0 y) (F1 y)).trans (by linarith [F1 y])
    have s3 : ∫ y, bent η C (F y) ∂(T (x.1, a)) ≤ ∫ y, (τ.pay x.1 a y + purse B (q * H + j) (next τ M H x a y)) ∂(T (x.1, a))
        + (R + η * C ^ 2 / 4 + C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 a) - j * c.under z - q * b) := by
      have := integral_mono ib (iS.add (integrable_const (R + η * C ^ 2 / 4 + C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 a)
        - j * c.under z - q * b))) fun y => by
          have := hn hg y
          change bent η C (R + (τ.pay x.1 a y + c.V z j (τ.move x.1 a y))) ≤ _
          simp only [Pi.add_apply]; linarith
      refine this.trans (le_of_eq ?_)
      rw [integral_add' iS (integrable_const _)]; simp
    have s4 := purse_step B hC hκ hk hℓ (q * H + j) x
    have s5 := L.price x.1 a ho hg
    have s6 : 8 / (3 * η) * L.K z x.1 a ≤ 16 * M.bonus z x.1 a := by
      have h1 := L.cost z x.1 a
      have h2 : 8 / (3 * η) = 16 * κ / L.e z := by rw [hη]; field_simp; norm_num
      rw [h2, div_mul_eq_mul_div, div_le_iff₀ ez]; linarith
    have er : c.err x = 2 * c.over z j x.1 + c.under z := by unfold Claims.err; rw [hz, hx]; rfl
    rw [er] at s4
    rw [← hadef] at s4
    have e1 : (q * H + (j + 1)) = q * H + j + 1 := by ring
    rw [e1]
    have e2 : (18 * k + C / ℓ) * L.gain x.2.1 x.1 a = 18 * (k * L.gain x.2.1 x.1 a) + C / ℓ * L.gain x.2.1 x.1 a := by ring
    rw [e2] at s4
    push_cast; linarith
  · have h1 := bent_le (C := C) η0.le (add_nonneg hR V0) (by linarith)
    have h2 := purse_floor B hC hκ hk hℓ hq j x hx hs
    have h3 : C ≤ C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 (c.play x)) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ hℓ]; exact mul_le_mul_of_nonneg_left (not_lt.1 hg) hC.le
    have h4 := c.V_le z (j + 1) x.1
    have h5 := mul_nonneg hk k0
    rw [hz] at h2
    linarith

include hC hκ hk hℓ in
/-- **Inside an episode.** What the critic claims is paid out, or drawn from the purse, as long as the frozen memory is not too old. When it
is too old the claim is written off, at most `C`, and `spent` pays for that. -/
lemma claim {q : ℕ} (hq : Holds (H := H) (s0 := s0) B b q) {z : Z} {η : ℝ} (hη : η = L.e z / (6 * κ)) (hηC : η * C ≤ 1) : ∀ j x R,
    x.2.2.2 = j + 1 → E.on (j + 1) x.1 → x.2.2.1 = z → L.Older z x.2.1 → 0 ≤ L.spent z x.2.1 →
    0 ≤ R → R + E.cap (j + 1) x.1 ≤ C →
    bent η C (R + c.V z (j + 1) x.1) + (j + 1 : ℕ) * c.under z + q * b
        + C ^ 2 / (6 * κ) * (if x.2.2.2 = H then L.e x.2.1 else 0)
      ≤ R + η * C ^ 2 / 4 + purse B (q * H + (j + 1)) x + C / ℓ * L.spent z x.2.1 := by
  have η0 : 0 < η := by rw [hη]; exact div_pos (L.e_pos z) (by positivity)
  intro j
  induction j with
  | zero =>
    intro x R hx hs hz ho hs0 hR hRC
    refine claim_step B hC hκ hk hℓ hq hη hηC hx hs hz ho hR hRC fun _ y => ?_
    have h1 := hq _ (next_last (τ := τ) (M := M) E hx hs (c.play x) y)
    have h2 := E.cap_step (c.play x) y hs
    have h3 := E.cap_nonneg 0 (τ.move x.1 (c.play x) y)
    have h4 := τ.pay_nonneg x.1 (c.play x) y
    have h5 := bent_le (C := C) η0.le (add_nonneg hR h4) (by linarith)
    have h6 : 0 ≤ C / ℓ * (L.spent z x.2.1 + L.gain x.2.1 x.1 (c.play x)) :=
      mul_nonneg (by positivity) (add_nonneg hs0 (L.gain_nonneg _ _ _))
    rw [c.V_zero, add_zero, Nat.cast_zero, zero_mul, add_zero, add_zero]; linarith
  | succ j ih =>
    intro x R hx hs hz ho hs0 hR hRC
    refine claim_step B hC hκ hk hℓ hq hη hηC hx hs hz ho hR hRC fun _ y => ?_
    have en := next_more (τ := τ) (M := M) (H := H) hx (c.play x) y
    have h1 := ih (next τ M H x (c.play x) y) (R + τ.pay x.1 (c.play x) y) (by rw [en]) (by rw [en]; exact E.step _ y hs) (by rw [en]; exact hz)
      (by rw [en]; exact L.older_step _ _ y ho) (by rw [en]; dsimp only; rw [L.spent_step]; exact add_nonneg hs0 (L.gain_nonneg _ _ _))
      (add_nonneg hR (τ.pay_nonneg _ _ _)) (by rw [en]; have := E.cap_step (c.play x) y hs; dsimp only; linarith)
    have a0 : 0 ≤ C ^ 2 / (6 * κ) * (if (next τ M H x (c.play x) y).2.2.2 = H then L.e (next τ M H x (c.play x) y).2.1 else 0) :=
      mul_nonneg (by positivity) (by split_ifs; exacts [(L.e_pos _).le, le_rfl])
    have e1 : (next τ M H x (c.play x) y).1 = τ.move x.1 (c.play x) y := by rw [en]
    rw [next_live, L.spent_step, e1] at h1
    rw [← add_assoc R]
    rw [next_live] at a0
    linarith

include hC hκ hk hℓ in
/-- **Episode by episode.** Any `b` that the critic claims at every start, up to its charge and the memory's error, is earned. Each episode costs `C² e / (6 κ)`, critic errors, and what it teaches. -/
theorem holds (hH : 0 < H) (hbC : b ≤ C) (hopt : ∀ z, b ≤ c.V z H s0 + H * c.under z + L.e z / κ * (C ^ 2 / 8)) (q : ℕ) : Holds (H := H) (s0 := s0) B b q := by
  induction q with
  | zero =>
    intro x _
    rw [Nat.cast_zero, zero_mul, Nat.zero_mul]
    unfold purse
    exact add_nonneg (add_nonneg le_rfl (mul_nonneg (by positivity) (B.nonneg _ _))) (mul_nonneg (by positivity) (L.room_nonneg _ _))
  | succ q ih =>
    intro x hx
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    obtain ⟨h1, h2, h3⟩ := hx
    have hV : ∀ z, c.V z (j + 1) x.1 = c.V z (j + 1) s0 := fun z => by rw [h1]
    have ez := L.e_pos x.2.1
    have on : E.on (j + 1) x.1 := h1 ▸ E.start
    set η := L.e x.2.1 / (6 * κ) with hη
    have ea : C ^ 2 / (6 * κ) * L.e x.2.1 = η * C ^ 2 := by rw [hη]; ring
    have en : (q + 1) * (j + 1) = q * (j + 1) + (j + 1) := by ring
    rw [en]
    rcases le_or_gt (η * C) 1 with hc | hc
    · have g := claim B hC hκ hk hℓ ih hη hc j x 0 h3 on h2 (L.older_refl _) (L.spent_self _).ge le_rfl
        (by rw [zero_add]; exact E.cap_le on)
      have o := hopt x.2.1
      have b := le_bent (η := η) (C := C) (by rw [hη]; positivity) (0 + c.V x.2.1 (j + 1) x.1)
      rw [ite_eq_left h3, L.spent_self, ea] at g
      have e2 : L.e x.2.1 / κ * (C ^ 2 / 8) = 3 / 4 * (η * C ^ 2) := by rw [hη]; field_simp; ring
      rw [e2, ← hV] at o
      push_cast at g o ⊢; linarith
    · have f := purse_floor B hC hκ hk hℓ ih j x h3 on
      rw [ite_eq_left h3, ea] at f
      have b2 : C ≤ η * C ^ 2 := by nlinarith
      have b3 := c.under_nonneg x.2.2.1
      have b4 := mul_nonneg (show 0 ≤ 18 * k + C / ℓ by positivity) (L.gain_nonneg x.2.1 x.1 (c.play x))
      have b5 : 0 ≤ ((j + 1 : ℕ) : ℝ) * c.under x.2.2.1 := mul_nonneg (Nat.cast_nonneg _) b3
      push_cast at f b5 ⊢; linarith

end Life

/-! ### 5. The same thing said with policies and laws of histories -/

section Real

variable (τ : Task S A Y) (M : Memo S A Y Z) (H : ℕ) (T : Kernel (S × A) Y) [IsMarkovKernel T]

/-- What is seen after acting: the pay and the outcome. -/
noncomputable def seen : Kernel (S × A) (ℝ × Y) := (Kernel.id ×ₖ T).map fun q : (S × A) × Y => (τ.pay q.1.1 q.1.2 q.2, q.2)

lemma seen_fun_meas : Measurable fun q : (S × A) × Y => (τ.pay q.1.1 q.1.2 q.2, q.2) := τ.pay_meas.prodMk measurable_snd

instance : IsMarkovKernel (seen τ T) := Kernel.IsMarkovKernel.map _ (seen_fun_meas τ)

lemma seen_apply (p : S × A) : seen τ T p = (T p).map fun y => (τ.pay p.1 p.2 y, y) := by
  have m2 : Measurable fun y : Y => (p, y) := measurable_const.prodMk measurable_id
  rw [seen, Kernel.map_apply _ (seen_fun_meas τ), Kernel.prod_apply, Kernel.id_apply, Measure.dirac_prod, Measure.map_map (seen_fun_meas τ) m2]
  rfl

lemma seen_integral (p : S × A) {F : ℝ × Y → ℝ} (hF : Measurable F) : ∫ o, F o ∂(seen τ T p) = ∫ y, F (τ.pay p.1 p.2 y, y) ∂(T p) := by
  have m : Measurable fun y => (τ.pay p.1 p.2 y, y) := (pay_meas' p.1 p.2).prodMk measurable_id
  rw [seen_apply, integral_map m.aemeasurable hF.aestronglyMeasurable]

lemma seen_lintegral (p : S × A) {F : ℝ × Y → ℝ≥0∞} (hF : Measurable F) : ∫⁻ o, F o ∂(seen τ T p) = ∫⁻ y, F (τ.pay p.1 p.2 y, y) ∂(T p) := by
  have m : Measurable fun y => (τ.pay p.1 p.2 y, y) := (pay_meas' p.1 p.2).prodMk measurable_id
  rw [seen_apply, lintegral_map hF m]

/-- The world `T`. -/
noncomputable def real : Env S A (ℝ × Y) where
  obs := seen τ T
  markov := inferInstance
  step s a o := τ.move s a o.2
  step_meas := τ.move_meas.comp (measurable_fst.prodMk measurable_snd.snd)

/-- The same world, with the agent's memory and clock carried along. -/
noncomputable def self : Env (Full S Z) A (ℝ × Y) where
  obs := (seen τ T).comap (fun q : Full S Z × A => (q.1.1, q.2)) (measurable_fst.fst.prodMk measurable_snd)
  markov := inferInstance
  step x a o := next τ M H x a o.2
  step_meas := (next_meas H).comp (measurable_fst.prodMk measurable_snd.snd)

/-- State, memory and clock after a history, computed by the writes alone. The world does not appear. -/
def after (x0 : Full S Z) : ∀ n, Hist A (ℝ × Y) n → Full S Z
  | 0, _ => x0
  | n + 1, h => next τ M H (after x0 n (Fin.init h)) (h (Fin.last n)).1 (h (Fin.last n)).2.2

variable {τ M H T}

lemma self_state (x0 : Full S Z) : ∀ n h, (self τ M H T).state x0 n h = after τ M H x0 n h
  | 0, _ => rfl
  | n + 1, h => by rw [Env.state, after, self_state x0 n]; rfl

lemma after_meas (x0 : Full S Z) : ∀ n, Measurable (after τ M H x0 n)
  | 0 => measurable_const
  | n + 1 => by
    have h1 := (after_meas x0 n).comp (measurable_init (A := A) (O := ℝ × Y) (k := n))
    have h2 : Measurable fun h : Hist A (ℝ × Y) (n + 1) => h (Fin.last n) := measurable_pi_apply _
    exact (next_meas H).comp ((h1.prodMk h2.fst).prodMk h2.snd.snd)

lemma after_fst (x0 : Full S Z) : ∀ n h, (after τ M H x0 n h).1 = (real τ T).state x0.1 n h
  | 0, _ => rfl
  | n + 1, h => by
    rw [after, Env.state, ← after_fst x0 n]
    unfold next; split_ifs <;> rfl

lemma self_law (x0 : Full S Z) (π : Policy A (ℝ × Y)) : ∀ n, (self τ M H T).law x0 π n = (real τ T).law x0.1 π n
  | 0 => rfl
  | n + 1 => by
    rw [Env.law, Env.law, self_law x0 π n]
    have : (self τ M H T).obsAt x0 n = (real τ T).obsAt x0.1 n := by
      ext p : 1
      rw [Kernel.comap_apply, Kernel.comap_apply]
      change (seen τ T) (((self τ M H T).state x0 n p.1).1, p.2) = (seen τ T) ((real τ T).state x0.1 n p.1, p.2)
      rw [self_state, after_fst (T := T)]
    exact congrArg (fun κ' => ((((real τ T).law x0.1 π n) ⊗ₘ π.act n) ⊗ₘ κ').map snoc) this

variable {s0 : S} {C : ℝ} {E : Rounds τ H s0 C}

/-- The agent, as a policy: act by the frozen critic of the memory that the history leaves behind. -/
noncomputable def Claims.agent (c : Claims τ M E) (x0 : Full S Z) : Policy A (ℝ × Y) :=
  Policy.det (fun n h => c.play (after τ M H x0 n h)) fun n => (play_meas c).comp (after_meas x0 n)

lemma flat_envelope {X : Type*} [MeasurableSpace X] (F : Env X A (ℝ × Y)) {b : ℝ} (hb : 0 ≤ b)
    (h : ∀ x a, ∫⁻ o, ‖o.1‖ₑ ∂(F.obs (x, a)) ≤ ENNReal.ofReal b) : F.Envelope Prod.fst 1 fun n _ => ENNReal.ofReal (n * b) where
  meas _ := measurable_const
  step n x a := by
    have : IsProbabilityMeasure (F.obs (x, a)) := inferInstance
    rw [lintegral_add_right _ measurable_const, lintegral_const, measure_univ, mul_one]
    refine (add_le_add_left (h x a) _).trans (le_of_eq ?_)
    rw [ENNReal.coe_one, one_mul, ← ENNReal.ofReal_add hb (by positivity)]; congr 1; push_cast; ring

lemma seen_top (p : S × A) {b : ℝ} (hb : τ.top ≤ b) : ∫⁻ o, ‖o.1‖ₑ ∂(seen τ T p) ≤ ENNReal.ofReal b := by
  rw [seen_lintegral τ T p measurable_fst.eNorm]
  refine (lintegral_mono (g := fun _ => ENNReal.ofReal b) fun y => ?_).trans (by simp)
  rw [Real.eNorm_of_nonneg (τ.pay_nonneg _ _ _)]; exact ENNReal.ofReal_le_ofReal ((τ.pay_le _ _ _).trans hb)

/-- What the agent earns, plus what the critic gets wrong where the agent goes, is the total `sum`. -/
lemma sum_eq (c : Claims τ M E) (hC : 0 ≤ C) (x0 : Full S Z) (n : ℕ) :
    c.sum T n x0 = (real τ T).ret x0.1 (c.agent x0) Prod.fst 1 n
      + ∑ j ∈ Finset.range n, ∫ h, c.err (after τ M H x0 j h) ∂((real τ T).law x0.1 (c.agent x0) j) := by
  have t0 : 0 ≤ τ.top := top_nonneg τ T (x0.1, c.play x0)
  have hW := flat_envelope (self τ M H T) (b := τ.top + 3 * C) (by linarith) fun x a => seen_top (T := T) (x.1, a) (by linarith)
  have sm := fun n => sum_mem c T hC n
  have hr : Measurable (Prod.fst : ℝ × Y → ℝ) := measurable_fst
  have h := Env.value_sub_ret (N := n) (x0 := x0) hW one_pos hr ENNReal.ofReal_ne_top (fun n => (sm n).1) (fun n x => by
    rw [Real.eNorm_of_nonneg ((sm n).2 x).1]; exact ENNReal.ofReal_le_ofReal ((sm n).2 x).2) (fun _ => rfl) (c.agent x0)
  rw [h]
  have er : (self τ M H T).ret x0 (c.agent x0) Prod.fst 1 n = (real τ T).ret x0.1 (c.agent x0) Prod.fst 1 n := by
    unfold Env.ret; rw [self_law]
  rw [er]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have hπ : (c.agent x0).act j = Kernel.deterministic (fun h => c.play ((self τ M H T).state x0 j h))
      ((play_meas c).comp ((self τ M H T).measurable_state x0 j)) := by
    simp only [Claims.agent, Policy.det, self_state]
  have mB := Env.measurable_backup (E := self τ M H T) (γ := 1) hr (sm (n - 1 - j)).1
  rw [Env.integral_visit_det (E := self τ M H T) (x0 := x0) (play_meas c) hπ (F := fun x a => c.sum T (n - 1 - j + 1) x
    - (self τ M H T).backup Prod.fst 1 (c.sum T (n - 1 - j)) x a) (((sm _).1.comp measurable_fst).sub mB), self_law]
  simp only [self_state, NNReal.coe_one, one_pow, one_mul]
  refine integral_congr_ae (Filter.Eventually.of_forall fun h => ?_)
  set x := after τ M H x0 j h
  have e1 : (self τ M H T).backup Prod.fst 1 (c.sum T (n - 1 - j)) x (c.play x) =
      ∫ y, (τ.pay x.1 (c.play x) y + c.sum T (n - 1 - j) (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) := by
    have := seen_integral τ T (x.1, c.play x) (F := fun o => o.1 + ((1 : ℝ≥0) : ℝ) * c.sum T (n - 1 - j) (next τ M H x (c.play x) o.2))
      (measurable_fst.add (((sm _).1.comp ((next_meas' x (c.play x)).comp measurable_snd)).const_mul _))
    simp only [NNReal.coe_one, one_mul] at this
    rw [← this]
    unfold Env.backup; simp only [NNReal.coe_one, one_mul]; rfl
  have ip := pay_int (τ := τ) (T := T) x.1 (c.play x)
  have i1 : Integrable (fun y => c.sum T (n - 1 - j) (next τ M H x (c.play x) y)) (T (x.1, c.play x)) := by
    have m1 : Measurable fun y => c.sum T (n - 1 - j) (next τ M H x (c.play x) y) := (sm _).1.comp (next_meas' x (c.play x))
    exact bdd_int m1 fun y => by rw [abs_of_nonneg ((sm _).2 _).1]; exact ((sm _).2 _).2
  dsimp only
  rw [e1]
  change ∫ y, (τ.pay x.1 (c.play x) y + c.err x + c.sum T (n - 1 - j) (next τ M H x (c.play x) y)) ∂(T (x.1, c.play x)) - _ = _
  have i2 : Integrable (fun y => τ.pay x.1 (c.play x) y + c.err x) (T (x.1, c.play x)) := ip.add (integrable_const _)
  rw [integral_add i2 i1, integral_add ip (integrable_const _), integral_add ip i1]
  simp only [integral_const, probReal_univ, one_smul]
  ring

variable [Finite A] [Nonempty A]

/-- No policy, whatever it remembers or knows, beats `best`. -/
lemma ret_le_best (s : S) (π : Policy A (ℝ × Y)) (n : ℕ) : (real τ T).ret s π Prod.fst 1 n ≤ best τ T n s := by
  have t0 : 0 ≤ τ.top := top_nonneg τ T (s, Classical.arbitrary A)
  have hW := flat_envelope (real τ T) (b := τ.top) t0 fun x a => seen_top (T := T) (x, a) le_rfl
  have bm := fun n => best_mem (τ := τ) (T := T) n
  have h := Env.value_sub_ret (N := n) (x0 := s) hW one_pos measurable_fst ENNReal.ofReal_ne_top (fun n => (bm n).1) (fun n x => by
    rw [Real.eNorm_of_nonneg ((bm n).2 x).1]; exact ENNReal.ofReal_le_ofReal ((bm n).2 x).2) (fun _ => rfl) π
  rw [h]
  refine le_add_of_nonneg_right (Finset.sum_nonneg fun j _ => mul_nonneg (by positivity) (integral_nonneg fun q => sub_nonneg.2 ?_))
  have := seen_integral τ T q (F := fun o => o.1 + ((1 : ℝ≥0) : ℝ) * best τ T (n - 1 - j) (τ.move q.1 q.2 o.2))
    (measurable_fst.add (((bm _).1.comp ((move_meas' q.1 q.2).comp measurable_snd)).const_mul _))
  refine (this.trans ?_).trans_le (le_ciSup (f := fun a => ∫ y, (τ.pay q.1 a y + best τ T (n - 1 - j) (τ.move q.1 a y)) ∂(T (q.1, a)))
    (Set.finite_range _).bddAbove q.2)
  simp only [NNReal.coe_one, one_mul]

lemma best_split (E : Rounds τ H s0 C) : ∀ q j s, E.on j s → best τ T (q * H + j) s ≤ q * best τ T H s0 + best τ T j s := by
  intro q
  induction q with
  | zero => intro j s _; simp
  | succ q ihq =>
    intro j
    induction j with
    | zero =>
      intro s hs
      rw [E.reset hs]
      have := ihq H s0 E.start
      have e : (q + 1) * H + 0 = q * H + H := by ring
      rw [e]; push_cast; simp only [best]; linarith
    | succ j ih =>
      intro s hs
      refine ciSup_le fun a => ?_
      have h1 := integral_mono (best_int (τ := τ) (T := T) ((q + 1) * H + j) s a) ((best_int (τ := τ) (T := T) j s a).add
        (integrable_const (((q + 1 : ℕ) : ℝ) * best τ T H s0))) fun y => by
          have := ih _ (E.step a y hs); simp only [Pi.add_apply]; linarith
      refine h1.trans ?_
      rw [integral_add' (best_int (τ := τ) (T := T) j s a) (integrable_const _)]
      have : ∫ y, (τ.pay s a y + best τ T j (τ.move s a y)) ∂(T (s, a)) ≤ best τ T (j + 1) s :=
        le_ciSup (f := fun a => ∫ y, (τ.pay s a y + best τ T j (τ.move s a y)) ∂(T (s, a))) (Set.finite_range _).bddAbove a
      simp only [integral_const, probReal_univ, one_smul]; linarith

/-- **Loss in one world, for claims that may be wrong anywhere**, against any `b` per episode that the critic claims at every start up to its
charge and the memory's error. `acc` bounds the errors the memory has at the starts of the episodes, `room` what there is to learn. The last
term is the critic's error at the states the agent itself visits. -/
theorem claims_loss {κ k ℓ : ℝ} {c : Claims τ M E} {L : Ledger M T κ k ℓ} (B : Tally c L) (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ)
    (hH : 0 < H) {b : ℝ} (hbC : b ≤ C) (hopt : ∀ z, b ≤ c.V z H s0 + H * c.under z + L.e z / κ * (C ^ 2 / 8)) (z0 : Z) (N : ℕ) :
    N * b - (real τ T).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * B.acc (N * H) (s0, z0, z0, H) + (18 * k + C / ℓ) * L.room (N * H) z0
        + ∑ j ∈ Finset.range (N * H), ∫ h, c.err (after τ M H (s0, z0, z0, H) j h) ∂((real τ T).law s0 (c.agent (s0, z0, z0, H)) j) := by
  have h1 := holds B hC hκ hk hℓ hH hbC hopt N (s0, z0, z0, H) ⟨rfl, rfl, rfl⟩
  unfold purse at h1
  rw [sum_eq c hC.le (s0, z0, z0, H)] at h1
  dsimp only at h1; linarith

/-- No policy earns more than `N` times the best episode. -/
lemma ret_le_episodes (E : Rounds τ H s0 C) (N : ℕ) (π : Policy A (ℝ × Y)) : (real τ T).ret s0 π Prod.fst 1 (N * H) ≤ N * best τ T H s0 := by
  refine (ret_le_best (τ := τ) (T := T) s0 π (N * H)).trans ?_
  cases N with
  | zero => simp [best]
  | succ q =>
    have := best_split (T := T) E q H s0 E.start
    have e : (q + 1) * H = q * H + H := by ring
    rw [e]; push_cast; linarith

/-- The price of the memory, in the form `optimism` asks for. -/
lemma cost_form {κ k ℓ : ℝ} (L : Ledger M T κ k ℓ) (hκ : 0 < κ) (z : Z) (s : S) (a : A) : L.K z s a ≤ L.e z / κ * M.bonus z s a := by
  rw [div_mul_eq_mul_div, le_div_iff₀ hκ, mul_comm]; exact L.cost _ _ _

/-- **Loss in one world**, for a critic whose shortfall is bounded everywhere, against every policy. -/
theorem frozen_loss {κ k ℓ : ℝ} {c : Critic τ M E} {L : Ledger M T κ k ℓ} (B : Tally c.toClaims L) (hC : 0 < C) (hκ : 0 < κ) (hk : 0 ≤ k) (hℓ : 0 < ℓ)
    (hH : 0 < H) (z0 : Z) (N : ℕ) (π : Policy A (ℝ × Y)) :
    (real τ T).ret s0 π Prod.fst 1 (N * H) - (real τ T).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * B.acc (N * H) (s0, z0, z0, H) + (18 * k + C / ℓ) * L.room (N * H) z0
        + ∑ j ∈ Finset.range (N * H), ∫ h, c.err (after τ M H (s0, z0, z0, H) j h) ∂((real τ T).law s0 (c.agent (s0, z0, z0, H)) j) := by
  have h1 := claims_loss B hC hκ hk hℓ hH ((best_le_cap (T := T) E H s0 E.start).trans (E.cap_le E.start))
    (fun z => optimism (T := T) c hC (z := z) (div_pos (L.e_pos z) hκ) (L.stand z) (cost_form L hκ z)) z0 N
  linarith [ret_le_episodes (T := T) E N π]

end Real

end General

/-! ### 6. The KDA memory in one linear world -/

section KDA

open Bamdp.Gaussian

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m]

section Column

variable {P : Matrix k k ℝ} {v : ℝ} {φ : k → ℝ}

/-- Second moment of the noise. -/
lemma noise_second (hv : 0 < v) (W : m → k → ℝ) (j : m) : Integrable (fun y : m → ℝ => (y j - φ ⬝ᵥ W j) ^ 2 * Belief.lik v φ W y) ∧
    ∫ y : m → ℝ, (y j - φ ⬝ᵥ W j) ^ 2 * Belief.lik v φ W y = v := by
  set c := φ ⬝ᵥ W j with hc
  have e0 : ∀ t, (t - c) ^ 2 * Belief.normal c v t = gaussianPDFReal c v.toNNReal t • (t - c) ^ 2 := fun t => by
    rw [normal_eq c hv, smul_eq_mul, mul_comm]
  have hL : MemLp (fun t : ℝ => t) 2 (gaussianReal c v.toNNReal) := memLp_id_gaussianReal 2
  have i2 : Integrable (fun t : ℝ => (t - c) ^ 2) (gaussianReal c v.toNNReal) := (hL.sub (memLp_const c)).integrable_sq
  have v2 : ∫ t, (t - c) ^ 2 ∂(gaussianReal c v.toNNReal) = v := by
    have h := variance_eq_integral (X := fun y : ℝ => y) (μ := gaussianReal c v.toNNReal) aemeasurable_id
    rw [variance_fun_id_gaussianReal, integral_id_gaussianReal, Real.coe_toNNReal _ hv.le] at h
    exact h.symm
  have hV0 : v.toNNReal ≠ 0 := (Real.toNNReal_pos.2 hv).ne'
  have n2 : Integrable (fun t => (t - c) ^ 2 * Belief.normal c v t) ∧ ∫ t, (t - c) ^ 2 * Belief.normal c v t = v := by
    simp only [e0]
    constructor
    · rw [gaussianReal_of_var_ne_zero _ hV0, integrable_withDensity_iff_integrable_smul' (measurable_gaussianPDF _ _)
        (Filter.Eventually.of_forall fun _ => gaussianPDF_lt_top)] at i2
      simpa [gaussianPDF, ENNReal.toReal_ofReal (gaussianPDFReal_nonneg _ _ _)] using i2
    · rw [← integral_gaussianReal_eq_integral_smul hV0]; exact v2
  let f : m → ℝ → ℝ := fun l t => (if l = j then (t - c) ^ 2 else 1) * Belief.normal (φ ⬝ᵥ W l) v t
  have e : ∀ y : m → ℝ, (y j - c) ^ 2 * Belief.lik v φ W y = ∏ l, f l (y l) := fun y => by
    simp only [f, Finset.prod_mul_distrib, Finset.prod_ite_eq', Finset.mem_univ, ite_true]; rfl
  have hf : ∀ l, Integrable (f l) := fun l => by
    by_cases h : l = j
    · subst h; simpa [f, hc] using n2.1
    · simpa [f, h] using (Belief.normal_integral _ hv).1
  simp only [e]
  refine ⟨Integrable.fintype_prod hf, ?_⟩
  rw [integral_fintype_prod_volume_eq_prod, Finset.prod_eq_single j]
  · simpa [f, hc] using n2.2
  · intro l _ h; simpa [f, h] using (Belief.normal_integral (φ ⬝ᵥ W l) hv).2
  · simp

lemma stepS_col (S : Matrix k m ℝ) (y : m → ℝ) (j : m) : (fun i => Belief.stepS v φ y P S i j) =
    (fun i => S i j) + (y j - φ ⬝ᵥ fun i => S i j) • Belief.gain v P φ := by
  funext i
  have : (vecMulVec (Belief.gain v P φ) φ * S) i j = Belief.gain v P φ i * (φ ⬝ᵥ fun i => S i j) := by
    rw [vecMulVec_mul]; simp [vecMulVec_apply, vecMul]
  simp only [Belief.stepS, Belief.kda, Matrix.sub_mul, Matrix.one_mul, Matrix.add_apply, Matrix.sub_apply, this, vecMulVec_apply, Pi.add_apply,
    Pi.smul_apply, smul_eq_mul]
  ring

/-- Writing one outcome of the true world raises its distance from the memory by at most what `log det P` falls, in the mean. -/
lemma energy_write (hv : 0 < v) (hP : P.PosDef) (S : Matrix k m ℝ) (W : m → k → ℝ) (j : m) :
    Integrable (fun y : m → ℝ => Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) (W j) * Belief.lik v φ W y) ∧
    ∫ y : m → ℝ, Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) (W j) * Belief.lik v φ W y ≤
      Belief.energy P (fun i => S i j) (W j) + Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) := by
  set μ : k → ℝ := fun i => S i j
  set c := φ ⬝ᵥ W j with hc
  set s := Belief.spread v P φ
  have sp : 0 < s := Belief.spread_pos hv hP
  set α := Belief.energy P μ (W j) - s⁻¹ * (c - φ ⬝ᵥ μ) ^ 2
  set β := v⁻¹ - s⁻¹
  set ζ := -(2 * s⁻¹ * (c - φ ⬝ᵥ μ))
  have e : ∀ y : m → ℝ, Belief.energy (Belief.stepP v φ P) (fun i => Belief.stepS v φ y P S i j) (W j) * Belief.lik v φ W y =
      (α - ζ * c) * Belief.lik v φ W y + ζ * (y j * Belief.lik v φ W y) + β * ((y j - c) ^ 2 * Belief.lik v φ W y) := fun y => by
    have h := Belief.bayes_step (φ := φ) hv hP μ (W j) (y j)
    rw [stepS_col]
    have h2 : Belief.energy (Belief.stepP v φ P) (μ + (y j - φ ⬝ᵥ μ) • Belief.gain v P φ) (W j) =
      α - ζ * c + ζ * y j + β * (y j - c) ^ 2 := by simp only [α, β, ζ]; linear_combination -h
    rw [h2]; ring
  have h0 := Belief.lik_integral (φ := φ) hv W
  have h1 := lik_mean (φ := φ) hv W j
  have h2 := noise_second (φ := φ) hv W j
  have i1 := h0.1.const_mul (α - ζ * c)
  have i2 := h1.1.const_mul ζ
  have i3 := h2.1.const_mul β
  have i12 : Integrable (fun y => (α - ζ * c) * Belief.lik v φ W y + ζ * (y j * Belief.lik v φ W y)) := i1.add i2
  simp only [e]
  refine ⟨i12.add i3, ?_⟩
  rw [integral_add i12 i3, integral_add i1 i2, integral_const_mul, integral_const_mul, integral_const_mul, h0.2, h1.2, h2.2]
  have hf := form_nonneg hP φ
  have e1 : (1 + φ ⬝ᵥ P *ᵥ φ / v) = s / v := by simp only [s, Belief.spread]; field_simp
  have g1 : β * v ≤ Real.log (1 + φ ⬝ᵥ P *ᵥ φ / v) := by
    have := Real.one_sub_inv_le_log_of_pos (show 0 < 1 + φ ⬝ᵥ P *ᵥ φ / v by positivity)
    refine le_trans (le_of_eq ?_) this
    rw [e1]; simp only [β]; field_simp
  have g2 : 0 ≤ s⁻¹ * (c - φ ⬝ᵥ μ) ^ 2 := by positivity
  simp only [α]; linarith

end Column

variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ]

/-- Whatever else the agent writes down as it goes: data for its critic, or nothing. -/
structure Notes (S A Y Λ : Type*) [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Λ] where
  note : Λ → S → A → Y → Λ
  note_meas : Measurable fun p : (Λ × (S × A)) × Y => note p.1.1 p.1.2.1 p.1.2.2 p.2

/-- The KDA memory `(P, S)`, and the notes. -/
abbrev Bel (k m Λ : Type*) [Fintype k] [DecidableEq k] := ({P : Matrix k k ℝ // P.PosDef} × Matrix k m ℝ) × Λ

/-- The world the memory would bet on: the mean of its belief. -/
def mean (z : Bel k m Λ) : m → k → ℝ := fun j i => z.1.2 i j

/-- Width of the belief along the features of `(s, a)`: `φᵀ P φ`. -/
noncomputable def width (G : Setup S A k m) (z : Bel k m Λ) (s : S) (a : A) : ℝ := G.φ s a ⬝ᵥ z.1.1.1 *ᵥ G.φ s a

lemma mean_meas : Measurable (mean : Bel k m Λ → m → k → ℝ) :=
  measurable_pi_iff.2 fun j => measurable_pi_iff.2 fun i => meas_entry (measurable_fst.snd) i j

lemma width_nonneg (G : Setup S A k m) (z : Bel k m Λ) (s : S) (a : A) : 0 ≤ width G z s a := form_nonneg z.1.1.2 _

/-- The world with weights `W`: outcomes are `W φ(s, a)` plus Gaussian noise. -/
noncomputable def world (G : Setup S A k m) (W : m → k → ℝ) : Kernel (S × A) (m → ℝ) := (model G).likK.comap (fun p => (W, p)) (by fun_prop)

instance (G : Setup S A k m) (W : m → k → ℝ) : IsMarkovKernel (world G W) := by unfold world; infer_instance

lemma world_integral (G : Setup S A k m) (W : m → k → ℝ) (s : S) (a : A) (F : (m → ℝ) → ℝ) :
    ∫ y, F y ∂(world G W (s, a)) = ∫ y, F y * Belief.lik G.v (G.φ s a) W y := by
  rw [world, Kernel.comap_apply]; exact integral_densKer (model G).likU_meas (fun _ _ => (model G).lik_nonneg _ _ _ _) _ F

/-- KDA writes at every step. It predicts with the mean of its belief, and its bonus is `κ φᵀPφ / (2 v)`. -/
noncomputable def kdaMemo (G : Setup S A k m) (κ : ℝ) (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ) : Memo S A (m → ℝ) (Bel k m Λ) where
  upd z s a y := ((⟨Belief.stepP G.v (G.φ s a) z.1.1.1, Belief.stepP_posDef G.v_pos z.1.1.2⟩, Belief.stepS G.v (G.φ s a) y z.1.1.1 z.1.2), Q.note z.2 s a y)
  upd_meas := by
    have h : Measurable fun p : (Bel k m Λ × (S × A)) × (m → ℝ) => (((p.1.2.1, p.1.1.1), p.1.2.2), p.2) :=
      ((measurable_fst.snd.fst.prodMk measurable_fst.fst.fst).prodMk measurable_fst.snd.snd).prodMk measurable_snd
    have h2 : Measurable fun p : (Bel k m Λ × (S × A)) × (m → ℝ) => ((p.1.1.2, p.1.2), p.2) :=
      (measurable_fst.fst.snd.prodMk measurable_fst.snd).prodMk measurable_snd
    exact ((model G).upd_meas.comp h).snd.prodMk (Q.note_meas.comp h2)
  guess := (model G).likK.comap (fun q => (mean q.1, q.2)) ((mean_meas.comp measurable_fst).prodMk measurable_snd)
  markov := inferInstance
  bonus z s a := κ / (2 * G.v) * width G z s a
  bonus_meas := by
    have hP : Measurable fun p : Bel k m Λ × (S × A) => p.1.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst.fst
    have hφ : Measurable fun p : Bel k m Λ × (S × A) => G.φ p.2.1 p.2.2 := G.φ_meas.comp measurable_snd
    exact (meas_dot hφ (meas_mulVec hP hφ)).const_mul _
  bonus_nonneg z s a := mul_nonneg (div_nonneg hκ (by have := G.v_pos; positivity)) (width_nonneg G z s a)

lemma gauss_stand (G : Setup S A k m) (κ : ℝ) (hκ : 0 ≤ κ) (Q : Notes S A (m → ℝ) Λ) (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) :
    Stand ((kdaMemo G κ hκ Q).guess (z, (s, a))) (world G W (s, a)) (swapCost G.v (G.φ s a) W (mean z)) := by
  intro f hf B hB
  have e1 : ∫ y, f y ∂((kdaMemo G κ hκ Q).guess (z, (s, a))) = ∫ y, f y * Belief.lik G.v (G.φ s a) (mean z) y := world_integral G (mean z) s a f
  have h := gauss_swap G W (mean z) s a (fun y => Real.exp (f y - B)) (hf.sub_const B).exp (Real.exp (-(2 * B))) (Real.exp_pos _)
    (fun y => Real.exp_le_exp.2 (by have := (abs_le.1 (hB y)).1; linarith))
    (fun y => Real.exp_le_one_iff.2 (by have := (abs_le.1 (hB y)).2; linarith))
  have p := Belief.lik_integral (φ := G.φ s a) G.v_pos (mean z)
  have q := Belief.lik_integral (φ := G.φ s a) G.v_pos W
  have i1 : Integrable fun y => f y * Belief.lik G.v (G.φ s a) (mean z) y := p.1.bdd_mul (c := B) hf.aestronglyMeasurable (Filter.Eventually.of_forall hB)
  have e2 : ∫ y, Real.log (Real.exp (f y - B)) * Belief.lik G.v (G.φ s a) (mean z) y = (∫ y, f y * Belief.lik G.v (G.φ s a) (mean z) y) - B := by
    simp only [Real.log_exp, sub_mul]
    rw [integral_sub i1 (p.1.const_mul B), integral_const_mul, p.2, mul_one]
  have pos : 0 < ∫ y, Real.exp (f y) ∂(world G W (s, a)) :=
    (Real.exp_pos _).trans_le (mean_mem' hf.exp (fun y => Real.exp_le_exp.2 (abs_le.1 (hB y)).1) fun y => Real.exp_le_exp.2 (abs_le.1 (hB y)).2).1
  have e3 : ∫ y, Real.exp (f y - B) * Belief.lik G.v (G.φ s a) W y = Real.exp (-B) * ∫ y, Real.exp (f y) ∂(world G W (s, a)) := by
    rw [world_integral, ← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall fun y => by dsimp only; rw [sub_eq_neg_add, Real.exp_add]; ring)
  change ∫ y, Real.log (Real.exp (f y - B)) * Belief.lik G.v (G.φ s a) (mean z) y ≤
    Real.log (∫ y, Real.exp (f y - B) * Belief.lik G.v (G.φ s a) W y) + swapCost G.v (G.φ s a) W (mean z) at h
  rw [e2, e3, Real.log_mul (Real.exp_pos _).ne' pos.ne', Real.log_exp] at h
  refine e1.le.trans ((sub_le_sub_iff_right B).1 (h.trans (le_of_eq ?_)))
  ring

/-- Squared distance of the true world from the memory, in units of the belief. The prior need not be right: this may start anywhere. -/
noncomputable def off (W : m → k → ℝ) (z : Bel k m Λ) : ℝ := apart z.1.1.1 W (mean z)

variable [Nonempty k] {G : Setup S A k m} {κ L ℓ : ℝ}

/-- A frozen memory's bonus is worth its price in information, until `log det P` has fallen by `ℓ` since it was frozen. -/
lemma bonus_price (hv : 0 < G.v) (hκ : 0 ≤ κ) (hℓ : 0 < ℓ) {P P' : Matrix k k ℝ} (hP : P.PosDef) (hP' : P'.PosDef) (φ : k → ℝ)
    (h0 : P'.det ≤ P.det) (h1 : ∀ x, (x ⬝ᵥ P *ᵥ x) * P'.det ≤ P.det * (x ⬝ᵥ P' *ᵥ x))
    (h2 : Real.log P.det - Real.log P'.det + Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v) < ℓ) :
    κ / (2 * G.v) * (φ ⬝ᵥ P *ᵥ φ) ≤ κ * slack ℓ * Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v) := by
  have dP := hP.det_pos
  have dP' := hP'.det_pos
  have q1 := form_nonneg hP' φ
  have l0 : 0 ≤ Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v) := Real.log_nonneg (le_add_of_nonneg_right (by positivity))
  have d0 := Real.log_le_log dP' h0
  have r1 : P.det ≤ Real.exp ℓ * P'.det := by
    have := Real.exp_le_exp.2 (show Real.log P.det - Real.log P'.det ≤ ℓ by linarith)
    rwa [Real.exp_sub, Real.exp_log dP, Real.exp_log dP', div_le_iff₀ dP'] at this
  have r2 : φ ⬝ᵥ P *ᵥ φ ≤ Real.exp ℓ * (φ ⬝ᵥ P' *ᵥ φ) := by
    have := (h1 φ).trans (mul_le_mul_of_nonneg_right r1 q1)
    exact le_of_mul_le_mul_right (this.trans_eq (by ring)) dP'
  have r3 := le_log_chord (div_nonneg q1 hv.le) hℓ (show Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v) ≤ ℓ by linarith)
  have c0 : 0 ≤ κ / (2 * G.v) := by positivity
  calc κ / (2 * G.v) * (φ ⬝ᵥ P *ᵥ φ) ≤ κ / (2 * G.v) * (Real.exp ℓ * (φ ⬝ᵥ P' *ᵥ φ)) := mul_le_mul_of_nonneg_left r2 c0
    _ = κ * Real.exp ℓ / 2 * (φ ⬝ᵥ P' *ᵥ φ / G.v) := by field_simp
    _ ≤ κ * Real.exp ℓ / 2 * ((Real.exp ℓ - 1) / ℓ * Real.log (1 + φ ⬝ᵥ P' *ᵥ φ / G.v)) := mul_le_mul_of_nonneg_left r3 (by positivity)
    _ = _ := by unfold slack; field_simp

/-- KDA memory against the world `W`. `ω > 0` only keeps the error off zero. -/
noncomputable def kdaLedger (hκ : 0 < κ) (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (Q : Notes S A (m → ℝ) Λ)
    (W : m → k → ℝ) {ω : ℝ} (hω : 0 < ω) : Ledger (kdaMemo G κ hκ.le Q) (world G W) κ (κ * slack ℓ) ℓ where
  e z := off W z + ω
  e_pos z := add_pos_of_nonneg_of_pos (apart_nonneg z.1.1.2 _ _) hω
  K z s a := swapCost G.v (G.φ s a) W (mean z)
  stand z s a := gauss_stand G κ hκ.le Q W z s a
  cost z s a := by
    have hv := G.v_pos
    have h := mul_le_mul_of_nonneg_left (swapCost_le hv z.1.1.2 (G.φ s a) W (mean z)) hκ.le
    have w := width_nonneg G z s a
    change κ * _ ≤ (off W z + ω) * (κ / (2 * G.v) * width G z s a)
    refine h.trans ?_
    have e : κ * ((2 * G.v)⁻¹ * (G.φ s a ⬝ᵥ z.1.1.1 *ᵥ G.φ s a * apart z.1.1.1 W (mean z))) = off W z * (κ / (2 * G.v) * width G z s a) := by
      unfold off width; field_simp
    rw [e]
    exact mul_le_mul_of_nonneg_right (le_add_of_nonneg_right hω.le) (by positivity)
  gain z s a := Real.log (1 + width G z s a / G.v)
  gain_nonneg z s a := Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (width_nonneg G z s a) G.v_pos.le))
  room n z := room G.v L n z.1.1.1
  room_meas n := by
    have hP : Measurable fun z : Bel k m Λ => z.1.1.1 := measurable_subtypeVal.comp measurable_fst.fst
    have ht : Measurable fun z : Bel k m Λ => (z.1.1.1)⁻¹.trace := Finset.measurable_sum _ fun i _ => meas_entry (meas_inv hP) i i
    exact (meas_det hP).log.add ((((ht.add_const _).div_const _).log).const_mul _)
  room_nonneg n z := room_nonneg G.v_pos hL0 z.1.1.2 n
  room_step n z s a _ := room_step G.v_pos (hL s a) z.1.1.2 n
  Older z z' := z'.1.1.1.det ≤ z.1.1.1.det ∧ ∀ x, (x ⬝ᵥ z.1.1.1 *ᵥ x) * z'.1.1.1.det ≤ z.1.1.1.det * (x ⬝ᵥ z'.1.1.1 *ᵥ x)
  older_refl z := ⟨le_rfl, fun x => (mul_comm _ _).le⟩
  older_step {z z'} s a y h := by
    have hv := G.v_pos
    have p' := z'.1.1.2
    have d1 := p'.det_pos
    have d2 := (Belief.stepP_posDef (φ := G.φ s a) hv p').det_pos
    have sp := Belief.spread_pos (φ := G.φ s a) hv p'
    have dd := Belief.det_stepP (φ := G.φ s a) hv p'
    have vs : G.v ≤ Belief.spread G.v z'.1.1.1 (G.φ s a) := le_add_of_nonneg_right (form_nonneg p' _)
    have dl : (Belief.stepP G.v (G.φ s a) z'.1.1.1).det ≤ z'.1.1.1.det := by
      refine le_of_mul_le_mul_right ?_ sp
      rw [dd]; exact mul_le_mul_of_nonneg_left vs d1.le
    refine ⟨dl.trans h.1, fun x => ?_⟩
    change (x ⬝ᵥ z.1.1.1 *ᵥ x) * (Belief.stepP G.v (G.φ s a) z'.1.1.1).det ≤ z.1.1.1.det * (x ⬝ᵥ Belief.stepP G.v (G.φ s a) z'.1.1.1 *ᵥ x)
    have g1 := step_form_ge (φ := G.φ s a) hv p' x
    refine le_of_mul_le_mul_right ?_ d1
    have g2 := mul_le_mul_of_nonneg_right (h.2 x) d2.le
    have g3 := mul_le_mul_of_nonneg_left g1 z.1.1.2.det_pos.le
    linarith
  spent z z' := Real.log z.1.1.1.det - Real.log z'.1.1.1.det
  spent_self z := sub_self _
  spent_step z z' s a y := by
    have := logdet_step (φ := G.φ s a) G.v_pos z'.1.1.2
    change Real.log z.1.1.1.det - Real.log (Belief.stepP G.v (G.φ s a) z'.1.1.1).det = Real.log z.1.1.1.det - Real.log z'.1.1.1.det
      + Real.log (1 + G.φ s a ⬝ᵥ z'.1.1.1 *ᵥ G.φ s a / G.v)
    linarith
  price {z z'} s a h h2 := bonus_price G.v_pos hκ.le hℓ z.1.1.2 z'.1.1.2 (G.φ s a) h.1 h.2 h2

/-- In any world, one write raises the squared distance by at most `m` times what the step teaches, in the mean. -/
lemma off_write (Q : Notes S A (m → ℝ) Λ) (hκ : 0 ≤ κ) (W : m → k → ℝ) (z : Bel k m Λ) (s : S) (a : A) :
    Integrable (fun y => off W ((kdaMemo G κ hκ Q).upd z s a y)) (world G W (s, a)) ∧
      ∫ y, off W ((kdaMemo G κ hκ Q).upd z s a y) ∂(world G W (s, a)) ≤ off W z + Fintype.card m * Real.log (1 + width G z s a / G.v) := by
  have h := fun j => energy_write (φ := G.φ s a) G.v_pos z.1.1.2 z.1.2 W j
  have e : ∀ z : Bel k m Λ, off W z = ∑ j, Belief.energy z.1.1.1 (fun i => z.1.2 i j) (W j) := fun z =>
    Finset.sum_congr rfl fun j _ => energy_symm _ _ _
  have e2 : ∀ y, off W ((kdaMemo G κ hκ Q).upd z s a y) * Belief.lik G.v (G.φ s a) W y =
      ∑ j, Belief.energy (Belief.stepP G.v (G.φ s a) z.1.1.1) (fun i => Belief.stepS G.v (G.φ s a) y z.1.1.1 z.1.2 i j) (W j)
        * Belief.lik G.v (G.φ s a) W y := fun y => by rw [e, Finset.sum_mul]; rfl
  constructor
  · rw [world, Kernel.comap_apply]
    change Integrable _ (densKer volume (model G).likU (W, (s, a)))
    rw [densKer_apply (model G).likU_meas, integrable_withDensity_iff_integrable_smul' (measurable_section (model G).likU_meas _).ennreal_ofReal
      (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)]
    refine (integrable_finsetSum Finset.univ fun j _ => (h j).1).congr (Filter.Eventually.of_forall fun y => ?_)
    dsimp only
    have p0 : 0 ≤ (model G).likU (W, (s, a)) y := (model G).lik_nonneg W s a y
    rw [← e2, ENNReal.toReal_ofReal p0, smul_eq_mul, mul_comm]; rfl
  · rw [world_integral]
    simp only [e2]
    rw [integral_finsetSum _ fun j _ => (h j).1, e]
    refine (Finset.sum_le_sum fun j _ => (h j).2).trans (le_of_eq ?_)
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; rfl

end KDA

/-! ### 7. The rate in one fixed world -/

section Rate

open Bamdp.Gaussian

/-- Episode starts among the next `n` steps, when `c` steps of the present episode are left. -/
def starts (H : ℕ) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | n + 1, c => (if c = H then 1 else 0) + starts H n (if c ≤ 1 then H else c - 1)

lemma starts_eq {H : ℕ} (hH : 0 < H) (q : ℕ) : starts H (q * H) H = q := by
  induction q with
  | zero => simp [starts]
  | succ q ih =>
    have h : ∀ j, j + 1 ≤ H → starts H (q * H + (j + 1)) (j + 1) = q + if j + 1 = H then 1 else 0 := by
      intro j
      induction j with
      | zero => intro _; rw [← add_assoc, starts]; simp only [zero_add, le_refl, ite_true]; rw [ih]; ring
      | succ j ihj =>
        intro hj
        rw [← add_assoc, starts, ite_eq_right (show ¬ j + 1 + 1 ≤ 1 by omega), Nat.add_sub_cancel, ihj (by omega),
          ite_eq_right (show ¬ j + 1 = H by omega)]
        ring
    obtain ⟨j, rfl⟩ : ∃ j, H = j + 1 := ⟨H - 1, by omega⟩
    have := h j le_rfl
    rw [ite_eq_left rfl] at this
    exact (congrArg (fun n => starts (j + 1) n (j + 1)) (Nat.succ_mul q (j + 1))).trans this

variable {k m : Type*} [Fintype k] [DecidableEq k] [Fintype m] [DecidableEq m] [Nonempty k]
variable {S A Λ : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Λ] {G : Setup S A k m} {τ : Task S A (m → ℝ)}
  {H : ℕ} {s0 : S} {C κ L ℓ : ℝ} {E : Rounds τ H s0 C} {Q : Notes S A (m → ℝ) Λ}

lemma next_clock {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z] {τ : Task S A Y}
    {M : Memo S A Y Z} {H : ℕ} (x : Full S Z) (a : A) (y : Y) : (next τ M H x a y).2.2.2 = if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1 := by
  unfold next; split_ifs <;> rfl

/-- In any world, the squared distance at every later episode start is in the mean at most today's plus `m` times what there is to learn. -/
noncomputable def kdaTally (hκ : 0 < κ) (hℓ : 0 < ℓ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) {ω : ℝ} (hω : 0 < ω)
    (c : Claims τ (kdaMemo G κ hκ.le Q) E) : Tally c (kdaLedger hκ hℓ hL hL0 Q W hω) where
  acc n x := starts H n x.2.2.2 * (off W x.2.1 + ω + Fintype.card m * room G.v L n x.2.1.1.1.1)
  nonneg n x := by
    have h1 : 0 ≤ off W x.2.1 := apart_nonneg x.2.1.1.1.2 _ _
    have h2 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 n
    positivity
  int n x := by
    simp only [next_live, next_clock]
    have h1 := (off_write (G := G) Q hκ.le W x.2.1 x.1 (c.play x)).1
    exact (((h1.add (integrable_const _)).add
      (integrable_const (Fintype.card m * room G.v L n (Belief.stepP G.v (G.φ x.1 (c.play x)) x.2.1.1.1.1)))).const_mul _)
  step n x := by
    simp only [next_live, next_clock]
    have h1 := off_write (G := G) Q hκ.le W x.2.1 x.1 (c.play x)
    have h2 := room_step (φ := G.φ x.1 (c.play x)) G.v_pos (hL x.1 (c.play x)) x.2.1.1.1.2 n
    set c' := if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1
    have e : ∀ y, off W ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (c.play x) y) + ω
        + Fintype.card m * room G.v L n ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (c.play x) y).1.1.1 =
        off W ((kdaMemo G κ hκ.le Q).upd x.2.1 x.1 (c.play x) y)
          + (ω + Fintype.card m * room G.v L n (Belief.stepP G.v (G.φ x.1 (c.play x)) x.2.1.1.1.1)) := fun y => add_assoc _ _ _
    simp only [e]
    rw [integral_const_mul, integral_add h1.1 (integrable_const _)]
    simp only [integral_const, probReal_univ, one_smul]
    have s1 : (starts H (n + 1) x.2.2.2 : ℝ) = (if x.2.2.2 = H then 1 else 0) + starts H n c' := by rw [starts]; push_cast; rfl
    rw [s1, add_mul]
    have m0 : (0 : ℝ) ≤ Fintype.card m := Nat.cast_nonneg _
    have r1 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 (n + 1)
    refine add_le_add ?_ (mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _))
    · change (if x.2.2.2 = H then off W x.2.1 + ω else 0) ≤ _
      split_ifs
      · rw [one_mul]; exact le_add_of_nonneg_right (mul_nonneg m0 r1)
      · rw [zero_mul]
    · have h3 := mul_le_mul_of_nonneg_left h2 m0
      have h4 := h1.2
      change _ ≤ off W x.2.1 + _ * Real.log (1 + G.φ x.1 (c.play x) ⬝ᵥ x.2.1.1.1.1 *ᵥ G.φ x.1 (c.play x) / G.v) at h4
      linarith

variable [Finite A] [Nonempty A]

/-- The critic's error at the states the agent visits, added up over `n` steps of its life in the world `W`: twice what the critic claims
beyond its own target, plus its bound `under` for the memory frozen then. -/
noncomputable def visited (W : m → k → ℝ) {hκ : 0 ≤ κ} (c : Claims τ (kdaMemo G κ hκ Q) E) (x0 : Full S (Bel k m Λ)) (n : ℕ) : ℝ :=
  ∑ j ∈ Finset.range n, ∫ h, c.err (after τ (kdaMemo G κ hκ Q) H x0 j h) ∂((real τ (world G W)).law x0.1 (c.agent x0) j)

/-- `claims_loss` for the KDA memory. -/
theorem kda_claims (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Claims τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) {b : ℝ} (hbC : b ≤ C)
    (hopt : ∀ ω (hω : 0 < ω) z, b ≤ c.V z H s0 + H * c.under z + (kdaLedger (G := G) hκ hℓ hL hL0 Q W hω).e z / κ * (C ^ 2 / 8)) :
    N * b - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (off W z0 + Fintype.card m * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c (s0, z0, z0, H) (N * H) := by
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hω : 0 < δ * (6 * κ) / (C ^ 2 * (N + 1)) := by positivity
  have h := claims_loss (kdaTally hκ hℓ hL hL0 W hω c) hC hκ (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hH hbC (hopt _ hω) z0 N
  refine h.trans ?_
  change C ^ 2 / (6 * κ) * (starts H (N * H) H * (off W z0 + δ * (6 * κ) / (C ^ 2 * (N + 1)) + Fintype.card m * room G.v L (N * H) z0.1.1.1))
    + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c (s0, z0, z0, H) (N * H) ≤ _
  rw [starts_eq hH]
  have e : C ^ 2 / (6 * κ) * (N * (off W z0 + δ * (6 * κ) / (C ^ 2 * (N + 1)) + Fintype.card m * room G.v L (N * H) z0.1.1.1)) =
      C ^ 2 / (6 * κ) * (N * (off W z0 + Fintype.card m * room G.v L (N * H) z0.1.1.1)) + δ * (N / (N + 1)) := by field_simp; ring
  have h1 : (N : ℝ) / (N + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have h2 := mul_le_mul_of_nonneg_left h1 hδ.le
  rw [e]; linarith

/-- **Frozen planning in one fixed world.** `N` episodes of `H` steps. The memory is frozen while an episode lasts. The critic is trained for
the world at the centre of the frozen belief, with pay plus `κ φᵀPφ / (2 v)`. For every world `W`, every policy, and a prior that need not
be right. -/
theorem kda_loss (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c : Critic τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ) (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (off W z0 + Fintype.card m * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c.toClaims (s0, z0, z0, H) (N * H) := by
  have h := kda_claims hκ hℓ hC hH hL0 hL c.toClaims z0 N W ((best_le_cap (T := world G W) E H s0 E.start).trans (E.cap_le E.start))
    fun ω hω z => optimism (T := world G W) c hC (z := z) (div_pos ((kdaLedger hκ hℓ hL hL0 Q W hω).e_pos z) hκ)
      ((kdaLedger hκ hℓ hL hL0 Q W hω).stand z) (cost_form _ hκ z)
  linarith [ret_le_episodes (T := world G W) E N π]

/-- **Only one path has to be right.** The critic may be wrong anywhere. Against any plan `g`, it pays for claiming too much where the agent goes,
and for claiming too little only where `g` would go in the world the frozen memory predicts. -/
theorem kda_loss_path (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (hcap : ∀ h, Measurable (E.cap h)) (c : Claims τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) (W : m → k → ℝ)
    {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) :
    N * worth τ (world G W) g H s0 - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C ^ 2 / (6 * κ) * (N * (off W z0 + Fintype.card m * room G.v L (N * H) z0.1.1.1))
        + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W (c.along hg hC.le hcap) (s0, z0, z0, H) (N * H) :=
  kda_claims hκ hℓ hC hH hL0 hL (c.along hg hC.le hcap) z0 N W ((worth_le_cap (T := world G W) hg E H s0 E.start).trans (E.cap_le E.start))
    fun ω hω z => by
      have h := optimism_path (T := world G W) hg c hC hcap (z := z) (div_pos ((kdaLedger hκ hℓ hL hL0 Q W hω).e_pos z) hκ)
        ((kdaLedger hκ hℓ hL hL0 Q W hω).stand z) (cost_form _ hκ z)
      change _ ≤ c.V z H s0 + H * (c.short g z H s0 / H) + _
      rwa [mul_div_cancel₀ _ (Nat.cast_ne_zero.2 hH.ne')]

/-- The bonus scale that balances the bound, for `N` episodes, distance `β` and information `J`. -/
noncomputable def scale (C ℓ β J : ℝ) (N : ℕ) : ℝ := C * √(N * β / (108 * slack ℓ * J))

lemma scale_pos {C ℓ β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) : 0 < scale C ℓ β J N := by
  have := slack_pos hℓ
  have : (0 : ℝ) < N := Nat.cast_pos.2 hN
  exact mul_pos hC (Real.sqrt_pos.2 (by positivity))

lemma balance {C ℓ β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) :
    C ^ 2 / (6 * scale C ℓ β J N) * (N * β) + (18 * (scale C ℓ β J N * slack ℓ) + C / ℓ) * J = C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) := by
  have w := slack_pos hℓ
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  set q := √(12 * slack ℓ * (N * β * J)) with hq
  have q0 : 0 < q := Real.sqrt_pos.2 (by positivity)
  have q2 : q ^ 2 = 12 * slack ℓ * (N * β * J) := Real.sq_sqrt (by positivity)
  have es : scale C ℓ β J N = C * (q / (36 * slack ℓ * J)) := by
    unfold scale; congr 1
    rw [← Real.sqrt_sq (show 0 ≤ q / (36 * slack ℓ * J) by positivity)]
    congr 1
    rw [div_pow, q2]; field_simp; norm_num
  have b1 : C ^ 2 / (6 * scale C ℓ β J N) * (N * β) = C * q / 2 := by
    have : C ^ 2 / (6 * scale C ℓ β J N) * (N * β) = C * (12 * slack ℓ * (N * β * J)) / (2 * q) := by rw [es]; field_simp; ring
    rw [this, ← q2]; field_simp
  rw [b1, es]; field_simp; ring

lemma rate_le {β J r x : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hr : r ≤ J) {n : ℝ} (hn : 0 ≤ n)
    (h : x + n * J ≤ β) :
    C ^ 2 / (6 * scale C ℓ β J N) * (N * (x + n * r)) + (18 * (scale C ℓ β J N * slack ℓ) + C / ℓ) * r ≤ C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) := by
  have κ0 := scale_pos hC hℓ hβ hJ hN
  have w := slack_pos hℓ
  have n0 : (0 : ℝ) < N := Nat.cast_pos.2 hN
  have h1 : x + n * r ≤ β := (add_le_add_right (mul_le_mul_of_nonneg_left hr hn) _).trans h
  have a1 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 n0.le) (show 0 ≤ C ^ 2 / (6 * scale C ℓ β J N) by positivity)
  have a2 := mul_le_mul_of_nonneg_left hr (show 0 ≤ 18 * (scale C ℓ β J N * slack ℓ) + C / ℓ by positivity)
  exact (add_le_add a1 a2).trans (balance hC hℓ hβ hJ hN).le

/-- **The rate, in one fixed world.** `β` is a guess of how far the world can be from the memory, at least its distance from the prior plus
`m` times the information in a life. No factor of `H` beyond the pay `C` of an episode and the logarithm in `J`. -/
theorem kda_rate {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Critic τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (W : m → k → ℝ) (hW : off W z0 + Fintype.card m * J ≤ β)
    (π : Policy A (ℝ × (m → ℝ))) :
    (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + visited W c.toClaims (s0, z0, z0, H) (N * H) :=
  (kda_loss (scale_pos hC hℓ hβ hJ hN) hℓ hC hH hL0 hL c z0 N W π).trans (add_le_add_left (rate_le hC hℓ hβ hJ hN hroom (Nat.cast_nonneg _) hW) _)

/-- **The rate against any plan `g`, for a critic that may be wrong anywhere.** `Claims.along` charges only what the critic misses on the path of
`g`. -/
theorem kda_rate_path {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hcap : ∀ h, Measurable (E.cap h)) (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (c : Claims τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E) (W : m → k → ℝ) (hW : off W z0 + Fintype.card m * J ≤ β)
    {g : ℕ → S → A} (hg : ∀ h, Measurable (g h)) :
    N * worth τ (world G W) g H s0 - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
      C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + visited W (c.along hg hC.le hcap) (s0, z0, z0, H) (N * H) :=
  (kda_loss_path (scale_pos hC hℓ hβ hJ hN) hℓ hC hH hL0 hL hcap c z0 N W hg).trans
    (add_le_add_left (rate_le hC hℓ hβ hJ hN hroom (Nat.cast_nonneg _) hW) _)

/-- In particular against every policy, history-dependent or not: one plan `g`, a best one in the world `W`, is all the critic must not undervalue. -/
theorem kda_rate_best_path [MeasurableSingletonClass A] {β J : ℝ} {N : ℕ} (hC : 0 < C) (hℓ : 0 < ℓ) (hβ : 0 < β) (hJ : 0 < J) (hN : 0 < N)
    (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hcap : ∀ h, Measurable (E.cap h)) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) (W : m → k → ℝ) (hW : off W z0 + Fintype.card m * J ≤ β) :
    ∃ (g : ℕ → S → A) (hg : ∀ h, Measurable (g h)), ∀ (c : Claims τ (kdaMemo G (scale C ℓ β J N) (scale_pos hC hℓ hβ hJ hN).le Q) E)
      (π : Policy A (ℝ × (m → ℝ))),
      (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
        C * (√(12 * slack ℓ * (N * β * J)) + J / ℓ) + visited W (c.along hg hC.le hcap) (s0, z0, z0, H) (N * H) := by
  obtain ⟨g, hg, e⟩ := exists_best_plan (τ := τ) (T := world G W)
  refine ⟨g, hg, fun c π => ?_⟩
  have h := kda_rate_path hC hℓ hβ hJ hN hH hL0 hL hcap z0 hroom c W hW hg
  rw [e] at h
  linarith [ret_le_episodes (T := world G W) E N π]

/-! ### 8. The mean over the prior -/

section Mean

variable (G Q) in
/-- Squared distance from memory to world at the episode starts among the next `n` steps, summed, in the mean over the agent's life in the
world `W`. -/
noncomputable def spread (hκ : 0 ≤ κ) (c : Claims τ (kdaMemo G κ hκ Q) E) : ℕ → (m → k → ℝ) × Full S (Bel k m Λ) → ℝ≥0∞
  | 0, _ => 0
  | n + 1, q => (if q.2.2.2.2 = H then ENNReal.ofReal (off q.1 q.2.2.1) else 0)
      + ∫⁻ y, spread hκ c n (q.1, next τ (kdaMemo G κ hκ Q) H q.2 (c.play q.2) y) ∂((model G).likK (q.1, (q.2.1, c.play q.2)))

lemma off_meas : Measurable fun q : (m → k → ℝ) × Bel k m Λ => off q.1 q.2 := by
  have hP : Measurable fun q : (m → k → ℝ) × Bel k m Λ => q.2.1.1.1 := measurable_subtypeVal.comp measurable_snd.fst.fst
  refine Finset.measurable_sum _ fun j _ => ?_
  have hd : Measurable fun q : (m → k → ℝ) × Bel k m Λ => mean q.2 j - q.1 j :=
    ((measurable_pi_apply j).comp (mean_meas.comp measurable_snd)).sub ((measurable_pi_apply j).comp measurable_fst)
  exact meas_dot hd (meas_mulVec (meas_inv hP) hd)

variable (hκ : 0 ≤ κ) (c : Claims τ (kdaMemo G κ hκ Q) E)

lemma spread_next (n : ℕ) (h : Measurable (spread G Q hκ c n)) : Measurable fun r : ((m → k → ℝ) × Full S (Bel k m Λ)) × (m → ℝ) =>
    spread G Q hκ c n (r.1.1, next τ (kdaMemo G κ hκ Q) H r.1.2 (c.play r.1.2) r.2) :=
  h.comp (measurable_fst.fst.prodMk ((next_meas H).comp ((measurable_fst.snd.prodMk ((play_meas c).comp measurable_fst.snd)).prodMk measurable_snd)))

lemma spread_meas (n : ℕ) : Measurable (spread G Q hκ c n) := by
  induction n with
  | zero => exact measurable_const
  | succ n ih =>
    have g : Measurable fun q : (m → k → ℝ) × Full S (Bel k m Λ) => (q.1, (q.2.1, c.play q.2)) :=
      measurable_fst.prodMk (measurable_snd.fst.prodMk ((play_meas c).comp measurable_snd))
    refine Measurable.add (Measurable.ite (measurable_snd.snd.snd.snd (MeasurableSet.singleton H))
      (off_meas.comp (measurable_fst.prodMk measurable_snd.snd.fst)).ennreal_ofReal measurable_const) ?_
    exact (spread_next hκ c n ih).lintegral_kernel_prod_right' (κ := (model G).likK.comap _ g)

/-- It never exceeds what `kdaTally` allows. -/
lemma spread_le (hκ' : 0 < κ) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (hL0 : 0 ≤ L) (W : m → k → ℝ) (n : ℕ) (x : Full S (Bel k m Λ)) :
    spread G Q hκ c n (W, x) ≤ ENNReal.ofReal (starts H n x.2.2.2 * (off W x.2.1 + Fintype.card m * room G.v L n x.2.1.1.1.1)) := by
  refine ENNReal.le_of_forall_pos_le_add fun δ hδ _ => ?_
  have hω : 0 < (δ : ℝ) / (starts H n x.2.2.2 + 1) := by positivity
  set ω := (δ : ℝ) / (starts H n x.2.2.2 + 1)
  let B := kdaTally (Q := Q) hκ' one_pos hL hL0 W hω c
  have key : ∀ n x, spread G Q hκ c n (W, x) ≤ ENNReal.ofReal (B.acc n x) := by
    intro n
    induction n with
    | zero => intro x; exact bot_le
    | succ n ih =>
      intro x
      refine le_trans ?_ (ENNReal.ofReal_le_ofReal (B.step n x))
      have i0 : 0 ≤ ∫ y, B.acc n (next τ (kdaMemo G κ hκ Q) H x (c.play x) y) ∂(world G W (x.1, c.play x)) :=
        integral_nonneg fun y => B.nonneg _ _
      have e0 : 0 ≤ off W x.2.1 := apart_nonneg x.2.1.1.1.2 _ _
      have t0 : (0 : ℝ) ≤ if x.2.2.2 = H then (kdaLedger hκ' one_pos hL hL0 Q W hω).e x.2.1 else 0 := by
        split_ifs
        · exact ((kdaLedger hκ' one_pos hL hL0 Q W hω).e_pos _).le
        · exact le_rfl
      rw [ENNReal.ofReal_add t0 i0]
      refine add_le_add ?_ ?_
      · dsimp only
        split_ifs
        · exact ENNReal.ofReal_le_ofReal (le_add_of_nonneg_right hω.le)
        · exact bot_le
      · rw [ofReal_integral_eq_lintegral_ofReal (B.int n x) (Filter.Eventually.of_forall fun y => B.nonneg _ _)]
        exact lintegral_mono fun y => ih _
  refine (key n x).trans ?_
  rw [show (δ : ℝ≥0∞) = ENNReal.ofReal δ from ENNReal.ofReal_coe_nnreal.symm, ← ENNReal.ofReal_add _ (NNReal.coe_nonneg δ)]
  · refine ENNReal.ofReal_le_ofReal ?_
    change (starts H n x.2.2.2 : ℝ) * (off W x.2.1 + ω + Fintype.card m * room G.v L n x.2.1.1.1.1) ≤ _
    have : (starts H n x.2.2.2 : ℝ) * ω ≤ δ := by
      have s0 : (0 : ℝ) < starts H n x.2.2.2 + 1 := by positivity
      rw [show (starts H n x.2.2.2 : ℝ) * ω = starts H n x.2.2.2 * δ / (starts H n x.2.2.2 + 1) by simp only [ω]; ring, div_le_iff₀ s0]
      have := δ.2; nlinarith
    linarith
  · have h1 : 0 ≤ off W x.2.1 := apart_nonneg x.2.1.1.1.2 _ _
    have h2 := room_nonneg G.v_pos hL0 x.2.1.1.1.2 n
    positivity

variable (G) in
/-- Worlds drawn from the belief `z`. -/
noncomputable def drawn (z : Bel k m Λ) (s : S) : Measure (m → k → ℝ) := (model G).postK (s, z.1)

instance (z : Bel k m Λ) (s : S) : IsProbabilityMeasure (drawn G z s) := by unfold drawn; infer_instance

lemma drawn_state (z : Bel k m Λ) (s s' : S) : drawn G z s = drawn G z s' := by
  unfold drawn DensityModel.postK
  rw [densKer_apply (model G).belief_meas, densKer_apply (model G).belief_meas]; rfl

/-- A world drawn from a belief is at squared distance `m k` from its centre, in the mean. -/
lemma off_mean (z : Bel k m Λ) (s : S) : ∫⁻ W, ENNReal.ofReal (off W z) ∂(drawn G z s) = ENNReal.ofReal (Fintype.card m * Fintype.card k) := by
  have hm : Measurable fun W : m → k → ℝ => off W z := off_meas.comp (f := fun W => (W, z)) (measurable_id.prodMk measurable_const)
  rw [drawn, (model G).lintegral_postK _ hm.ennreal_ofReal]
  have h := apart_mean z.1.1.2 z.1.2 (mean z)
  have e : ∀ W, off W z = apart z.1.1.1 (mean z) W := fun W => Finset.sum_congr rfl fun j _ => energy_symm _ _ _
  have n1 := (model G).belief_nonneg (s, z.1)
  have e2 : ∀ W, ENNReal.ofReal ((model G).belief (s, z.1) W) * ENNReal.ofReal (off W z) =
      ENNReal.ofReal (Belief.belief z.1.1.1 z.1.2 W * apart z.1.1.1 (mean z) W) := fun W => by
    rw [← ENNReal.ofReal_mul (n1 W), e]; rfl
  simp only [e2]
  rw [← ofReal_integral_eq_lintegral_ofReal h.1 (Filter.Eventually.of_forall fun W => mul_nonneg (n1 W) (apart_nonneg z.1.1.2 _ _)), h.2]
  congr 1
  have z0 : ∀ a : k → ℝ, Belief.energy z.1.1.1 a a = 0 := fun a => by simp [Belief.energy]
  have : ∀ j, Belief.energy z.1.1.1 (mean z j) (fun i => z.1.2 i j) = 0 := fun j => z0 _
  simp [this]

/-- By Bayes' rule the mean distance is `m k` again at every later episode start, whatever the agent does. -/
lemma spread_mean (n : ℕ) (x : Full S (Bel k m Λ)) :
    ∫⁻ W, spread G Q hκ c n (W, x) ∂(drawn G x.2.1 x.1) = starts H n x.2.2.2 * ENNReal.ofReal (Fintype.card m * Fintype.card k) := by
  induction n generalizing x with
  | zero => simp [spread, starts]
  | succ n ih =>
    have sm := (spread_next hκ c n (spread_meas hκ c n)).comp (f := fun p : (m → k → ℝ) × (m → ℝ) => ((p.1, x), p.2))
      ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
    have b := (model G).bayes_test (x.1, x.2.1.1) (c.play x) sm
    have hm : Measurable fun W : m → k → ℝ => if x.2.2.2 = H then ENNReal.ofReal (off W x.2.1) else 0 := by
      split_ifs
      · exact (off_meas.comp (f := fun W => (W, x.2.1)) (measurable_id.prodMk measurable_const)).ennreal_ofReal
      · exact measurable_const
    simp only [spread]
    rw [lintegral_add_left hm]
    have h2 : ∫⁻ W, ∫⁻ y, spread G Q hκ c n (W, next τ (kdaMemo G κ hκ Q) H x (c.play x) y) ∂((model G).likK (W, (x.1, c.play x))) ∂(drawn G x.2.1 x.1)
        = starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * ENNReal.ofReal (Fintype.card m * Fintype.card k) := by
      refine b.trans ?_
      have e : ∀ y, ∫⁻ W, spread G Q hκ c n (W, next τ (kdaMemo G κ hκ Q) H x (c.play x) y) ∂((model G).postK ((model G).upd (x.1, x.2.1.1) (c.play x) y))
          = starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) * ENNReal.ofReal (Fintype.card m * Fintype.card k) := fun y => by
        have h := ih (next τ (kdaMemo G κ hκ Q) H x (c.play x) y)
        rw [next_clock, next_live, drawn_state _ _ (G.move x.1 (c.play x) y)] at h
        exact h
      refine (lintegral_congr e).trans ?_
      rw [lintegral_const, measure_univ, mul_one]
    rw [h2, starts]
    generalize starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) = q
    by_cases h : x.2.2.2 = H
    · simp only [h, ite_true]; rw [off_mean]; push_cast; ring
    · simp [h]

/-- **Frozen planning, world by world with a mean over the prior.** In each world the loss is paid for by `X W`, whose mean over worlds drawn
from the prior is `N m k`: smaller than the bound `N (off W z0 + m J)` that holds in every world. The policy compared with may be the best one
for that world. -/
theorem kda_loss_mean (hκ : 0 < κ) (hℓ : 0 < ℓ) (hC : 0 < C) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L)
    (c' : Critic τ (kdaMemo G κ hκ.le Q) E) (z0 : Bel k m Λ) (N : ℕ) :
    ∃ X : (m → k → ℝ) → ℝ, Integrable X (drawn G z0 s0) ∧ ∫ W, X W ∂(drawn G z0 s0) = N * (Fintype.card m * Fintype.card k) ∧
      ∀ W, 0 ≤ X W ∧ X W ≤ N * (off W z0 + Fintype.card m * room G.v L (N * H) z0.1.1.1) ∧ ∀ π : Policy A (ℝ × (m → ℝ)),
        (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c'.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
          C ^ 2 / (6 * κ) * X W + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c'.toClaims (s0, z0, z0, H) (N * H) := by
  let c := c'.toClaims
  have fin : ∀ W n x, spread G Q hκ.le c n (W, x) ≠ ∞ := fun W n x => ne_top_of_le_ne_top ENNReal.ofReal_ne_top (spread_le hκ.le c hκ hL hL0 W n x)
  have mX : Measurable fun W => spread G Q hκ.le c (N * H) (W, (s0, z0, z0, H)) :=
    (spread_meas hκ.le c _).comp (f := fun W => (W, (s0, z0, z0, H))) (measurable_id.prodMk measurable_const)
  have hmean := spread_mean hκ.le c (N * H) (s0, z0, z0, H)
  dsimp only at hmean
  rw [starts_eq hH] at hmean
  have p0 : (0 : ℝ) ≤ Fintype.card m * Fintype.card k := by positivity
  refine ⟨fun W => (spread G Q hκ.le c (N * H) (W, (s0, z0, z0, H))).toReal, integrable_toReal_of_lintegral_ne_top mX.aemeasurable ?_, ?_, fun W =>
    ⟨ENNReal.toReal_nonneg, ?_, fun π => ?_⟩⟩
  · rw [hmean]; exact ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) ENNReal.ofReal_ne_top
  · rw [integral_toReal mX.aemeasurable (Filter.Eventually.of_forall fun W => (fin W _ _).lt_top), hmean, ENNReal.toReal_mul, ENNReal.toReal_natCast,
      ENNReal.toReal_ofReal p0]
  · have h := spread_le hκ.le c hκ hL hL0 W (N * H) (s0, z0, z0, H)
    dsimp only at h
    rw [starts_eq hH] at h
    refine ENNReal.toReal_le_of_le_ofReal ?_ h
    have h1 : 0 ≤ off W z0 := apart_nonneg z0.1.1.2 _ _
    have h2 := room_nonneg G.v_pos hL0 z0.1.1.2 (N * H)
    positivity
  refine le_of_forall_pos_le_add fun δ hδ => ?_
  have hω : 0 < δ * (6 * κ) / (C ^ 2 * (N + 1)) := by positivity
  set ω := δ * (6 * κ) / (C ^ 2 * (N + 1)) with hωe
  have lik : ∀ n x, ∫⁻ y, spread G Q hκ.le c n (W, next τ (kdaMemo G κ hκ.le Q) H x (c.play x) y) ∂(world G W (x.1, c.play x)) ≤
      spread G Q hκ.le c (n + 1) (W, x) := fun n x => le_add_self
  have ms : ∀ n x, Measurable fun y => spread G Q hκ.le c n (W, next τ (kdaMemo G κ hκ.le Q) H x (c.play x) y) := fun n x =>
    (spread_next hκ.le c n (spread_meas hκ.le c n)).comp (f := fun y => ((W, x), y)) (measurable_const.prodMk measurable_id)
  let B : Tally c (kdaLedger hκ hℓ hL hL0 Q W hω) :=
    { acc := fun n x => (spread G Q hκ.le c n (W, x)).toReal + starts H n x.2.2.2 * ω
      nonneg := fun n x => add_nonneg ENNReal.toReal_nonneg (by positivity)
      int := fun n x => by
        simp only [next_clock]
        exact (integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin W _ _) (lik n x))).add (integrable_const _)
      step := fun n x => by
        simp only [next_clock]
        rw [integral_add (integrable_toReal_of_lintegral_ne_top (ms n x).aemeasurable (ne_top_of_le_ne_top (fin W _ _) (lik n x))) (integrable_const _),
          integral_const, probReal_univ, one_smul, integral_toReal (ms n x).aemeasurable (Filter.Eventually.of_forall fun y => (fin W _ _).lt_top)]
        have s1 : spread G Q hκ.le c (n + 1) (W, x) = (if x.2.2.2 = H then ENNReal.ofReal (off W x.2.1) else 0)
          + ∫⁻ y, spread G Q hκ.le c n (W, next τ (kdaMemo G κ hκ.le Q) H x (c.play x) y) ∂(world G W (x.1, c.play x)) := rfl
        have s2 : (starts H (n + 1) x.2.2.2 : ℝ) = (if x.2.2.2 = H then 1 else 0) + starts H n (if x.2.2.2 ≤ 1 then H else x.2.2.2 - 1) := by
          rw [starts]; push_cast; rfl
        rw [s1, s2, ENNReal.toReal_add (by split_ifs <;> simp) (ne_top_of_le_ne_top (fin W _ _) (lik n x))]
        have h1 : 0 ≤ off W x.2.1 := apart_nonneg x.2.1.1.1.2 _ _
        change (if x.2.2.2 = H then off W x.2.1 + ω else 0) + _ ≤ _
        split_ifs
        all_goals first
          | rw [ENNReal.toReal_ofReal h1]; linarith
          | rw [ENNReal.toReal_zero]; linarith }
  have h := frozen_loss (c := c') B hC hκ (mul_nonneg hκ.le (slack_nonneg hℓ)) hℓ hH z0 N π
  refine h.trans ?_
  change C ^ 2 / (6 * κ) * ((spread G Q hκ.le c (N * H) (W, (s0, z0, z0, H))).toReal + starts H (N * H) H * ω)
    + (18 * (κ * slack ℓ) + C / ℓ) * room G.v L (N * H) z0.1.1.1 + visited W c (s0, z0, z0, H) (N * H) ≤ _
  rw [starts_eq hH]
  have e : C ^ 2 / (6 * κ) * (N * ω) = δ * (N / (N + 1)) := by rw [hωe]; field_simp
  have h1 : (N : ℝ) / (N + 1) ≤ 1 := (div_le_one (by positivity)).2 (by linarith)
  have h2 := mul_le_mul_of_nonneg_left h1 hδ.le
  rw [mul_add, e]; linarith

/-- **The rate in the mean over the prior**, against the best policy of each world. `D` is anything below the loss less critic errors; that it
is integrable is asked for, not derived. -/
theorem kda_rate_mean {J : ℝ} {N : ℕ} [Nonempty m] (hC : 0 < C) (hℓ : 0 < ℓ) (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L)
    (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (z0 : Bel k m Λ) (hroom : room G.v L (N * H) z0.1.1.1 ≤ J)
    (hβ : (0 : ℝ) < Fintype.card m * Fintype.card k)
    (c : Critic τ (kdaMemo G (scale C ℓ (Fintype.card m * Fintype.card k) J N) (scale_pos hC hℓ hβ hJ hN).le Q) E)
    (π : (m → k → ℝ) → Policy A (ℝ × (m → ℝ))) {D : (m → k → ℝ) → ℝ} (hD : Integrable D (drawn G z0 s0))
    (hDle : ∀ W, D W ≤ (real τ (world G W)).ret s0 (π W) Prod.fst 1 (N * H)
      - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) - visited W c.toClaims (s0, z0, z0, H) (N * H)) :
    ∫ W, D W ∂(drawn G z0 s0) ≤ C * (√(12 * slack ℓ * (N * (Fintype.card m * Fintype.card k) * J)) + J / ℓ) := by
  have κ0 := scale_pos hC hℓ hβ hJ hN
  obtain ⟨X, iX, eX, h⟩ := kda_loss_mean κ0 hℓ hC hH hL0 hL c z0 N
  have w := slack_pos hℓ
  set κ := scale C ℓ (Fintype.card m * Fintype.card k) J N
  have i2 : Integrable (fun W => C ^ 2 / (6 * κ) * X W + (18 * (κ * slack ℓ) + C / ℓ) * J) (drawn G z0 s0) := (iX.const_mul _).add (integrable_const _)
  refine (integral_mono hD i2 fun W => ?_).trans (le_of_eq ?_)
  · have a := (h W).2.2 (π W)
    have b := hDle W
    have r := mul_le_mul_of_nonneg_left hroom (show 0 ≤ 18 * (κ * slack ℓ) + C / ℓ by positivity)
    dsimp only; linarith
  · rw [integral_add (iX.const_mul _) (integrable_const _), integral_const_mul, eX, integral_const, probReal_univ, one_smul]
    exact balance hC hℓ hβ hJ hN

end Mean

/-! ### 9. A critic with no error exists -/

section Exact

variable {S A Y Z : Type*} [MeasurableSpace S] [MeasurableSpace A] [MeasurableSpace Y] [MeasurableSpace Z] [Finite A] [Nonempty A]
  {τ : Task S A Y} {H : ℕ} {s0 : S} {C : ℝ}

/-- Backward induction for the frozen memory, clipped to what the episode can still pay. -/
noncomputable def exactV (M : Memo S A Y Z) (E : Rounds τ H s0 C) (z : Z) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => min (min C (E.cap (h + 1) s)) (⨆ a, (∫ y, (τ.pay s a y + exactV M E z h (τ.move s a y)) ∂(M.guess (z, (s, a))) + M.bonus z s a))

lemma exact_critic [MeasurableSingletonClass A] (M : Memo S A Y Z) (E : Rounds τ H s0 C) (hC : 0 ≤ C) (hcap : ∀ h, Measurable (E.cap h)) :
    ∃ c : Critic τ M E, ∀ x, c.err x = 0 := by
  have hm : ∀ h, Measurable fun p : Z × S => exactV M E p.1 h p.2 := by
    intro h
    induction h with
    | zero => exact measurable_const
    | succ h ih =>
      have t : ∀ a, Measurable fun p : Z × S =>
          ∫ y, (τ.pay p.2 a y + exactV M E p.1 h (τ.move p.2 a y)) ∂(M.guess (p.1, (p.2, a))) + M.bonus p.1 p.2 a := fun a => by
        have g : Measurable fun p : Z × S => (p.1, (p.2, a)) := measurable_fst.prodMk (measurable_snd.prodMk measurable_const)
        have m : StronglyMeasurable fun q : (Z × S) × Y => τ.pay q.1.2 a q.2 + exactV M E q.1.1 h (τ.move q.1.2 a q.2) := by
          have g2 : Measurable fun q : (Z × S) × Y => ((q.1.2, a), q.2) := (measurable_fst.snd.prodMk measurable_const).prodMk measurable_snd
          exact ((τ.pay_meas.comp g2).add (ih.comp (measurable_fst.fst.prodMk (τ.move_meas.comp g2)))).stronglyMeasurable
        exact (m.integral_kernel_prod_right' (κ := M.guess.comap _ g)).measurable.add (M.bonus_meas.comp g)
      exact Measurable.min (measurable_const.min ((hcap (h + 1)).comp measurable_snd)) (Measurable.iSup t)
  have h0 : ∀ z h s, 0 ≤ exactV M E z h s := by
    intro z h
    induction h with
    | zero => intro s; exact le_rfl
    | succ h ih =>
      intro s
      exact le_min (le_min hC (E.cap_nonneg _ _)) (Real.iSup_nonneg fun a => add_nonneg
        (integral_nonneg fun y => add_nonneg (τ.pay_nonneg _ _ _) (ih _)) (M.bonus_nonneg _ _ _))
  have tm := fun h => target_meas (τ := τ) (M := M) (exactV M E) hm h
  obtain ⟨g, hg⟩ := exists_greedy (Q := fun h (p : Z × S) a => target τ M (exactV M E) p.1 h p.2 a) fun h a =>
    (tm h).comp (f := fun p : Z × S => (p.1, (p.2, a))) (measurable_fst.prodMk (measurable_snd.prodMk measurable_const))
  have hb : ∀ z h s, exactV M E z (h + 1) s ≤ target τ M (exactV M E) z h s (g h (z, s)) := fun z h s =>
    (min_le_right _ _).trans (ciSup_le fun a => hg.le h (z, s) a)
  refine ⟨{ V := exactV M E, act := fun z h s => g h (z, s), V_meas := hm, act_meas := fun h => hg.meas h, V_zero := fun _ _ => rfl, V_nonneg := h0,
            V_le := fun z h s => ?_, V_cap := fun z {h s} _ => ?_, under := fun _ => 0, under_meas := measurable_const,
            under_nonneg := fun _ => le_rfl, under_le := fun _ => hC, low := fun z {h s} a hs => ?_ }, fun x => ?_⟩
  · cases h with
    | zero => exact hC
    | succ h => exact (min_le_left _ _).trans (min_le_left _ _)
  · cases h with
    | zero => exact E.cap_nonneg _ _
    | succ h => exact (min_le_left _ _).trans (min_le_right _ _)
  · rw [add_zero]
    refine le_min (le_min ((min_le_left _ _).trans (E.cap_le hs)) (min_le_left _ _)) ((min_le_right _ _).trans ?_)
    exact le_ciSup (f := fun a => target τ M (exactV M E) z h s a) (Set.finite_range _).bddAbove a
  · unfold Claims.err Claims.over
    dsimp only
    rw [max_eq_left (sub_nonpos.2 (hb _ _ _))]; ring

end Exact

/-- Pay at most `1` per step, `ℓ = 1 / 2`, no critic error. -/
theorem kda_rate_exact [MeasurableSingletonClass A] {E : Rounds τ H s0 H} (hcap : ∀ h, Measurable (E.cap h)) {β J : ℝ} {N : ℕ} (hβ : 0 < β)
    (hJ : 0 < J) (hN : 0 < N) (hH : 0 < H) (hL0 : 0 ≤ L) (hL : ∀ s a, G.φ s a ⬝ᵥ G.φ s a ≤ L) (z0 : Bel k m Λ)
    (hroom : room G.v L (N * H) z0.1.1.1 ≤ J) :
    let M := kdaMemo G (scale H (1 / 2) β J N) (scale_pos (Nat.cast_pos.2 hH) (by norm_num) hβ hJ hN).le Q
    (∃ c : Critic τ M E, ∀ x, c.err x = 0) ∧ ∀ c : Critic τ M E, (∀ x, c.err x = 0) →
      ∀ W, off W z0 + Fintype.card m * J ≤ β → ∀ π : Policy A (ℝ × (m → ℝ)),
        (real τ (world G W)).ret s0 π Prod.fst 1 (N * H) - (real τ (world G W)).ret s0 (c.agent (s0, z0, z0, H)) Prod.fst 1 (N * H) ≤
          H * (3.6 * √(N * β * J) + 2 * J) := by
  have hC : (0 : ℝ) < H := Nat.cast_pos.2 hH
  refine ⟨exact_critic _ E hC.le hcap, fun c hc W hW π => ?_⟩
  have h := kda_rate hC (by norm_num) hβ hJ hN hH hL0 hL z0 hroom c W hW π
  have hv : visited W c.toClaims (s0, z0, z0, H) (N * H) = 0 := by simp [visited, hc]
  rw [hv, add_zero] at h
  refine h.trans (mul_le_mul_of_nonneg_left (add_le_add ?_ (le_of_eq (by ring))) hC.le)
  have p : (0 : ℝ) ≤ N * β * J := by positivity
  have e : (3.6 : ℝ) * √(N * β * J) = √(3.6 ^ 2 * (N * β * J)) := by rw [Real.sqrt_mul (show (0 : ℝ) ≤ 3.6 ^ 2 by norm_num), Real.sqrt_sq (show (0 : ℝ) ≤ 3.6 by norm_num)]
  rw [e]
  refine Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_right ?_ p)
  have := slack_half; norm_num at this ⊢; linarith

end Rate

/-! ### 10. A world where every hypothesis holds -/

namespace Cart

open Bamdp.Gaussian Bamdp.Gaussian.Cart

/-- The cart of `Bamdp.Gaussian.Cart`. Pay is nine tenths of the second outcome, clipped to `[0, 1]`, and one tenth for not pushing: a price on
the action, shifted so that pay stays nonnegative. -/
noncomputable def task (H : ℕ) : Task (ℕ × ℝ) Bool (Fin 2 → ℝ) where
  move := (cart H).move
  move_meas := (cart H).move_meas
  pay _ a y := 0.9 * clip 0 (y 1) + if a then 0 else 0.1
  pay_meas := (((clip_meas _).comp ((measurable_pi_apply 1).comp measurable_snd)).const_mul _).add
    ((Measurable.of_discrete (f := fun a : Bool => if a then (0 : ℝ) else 0.1)).comp measurable_fst.snd)
  pay_nonneg _ a y := by have := clip_ge 0 (y 1); cases a <;> simp <;> linarith
  top := 1
  pay_le _ a y := by have := clip_le (l := 0) zero_le_one (y 1); cases a <;> simp <;> linarith

def rounds {H : ℕ} (hH : 0 < H) : Rounds (task H) H (0, 0) H where
  on := (episodes hH).on
  start := (episodes hH).start
  step a y hs := (episodes hH).step a y hs
  reset hs := (episodes hH).reset hs
  cap h _ := h
  cap_nonneg h _ := Nat.cast_nonneg h
  cap_step {h s} a y _ := by have := (task H).pay_le s a y; simp only [task] at this ⊢; push_cast; linarith
  cap_le hs := (episodes hH).cap_le hs

/-- No notes. -/
def noNotes : Notes (ℕ × ℝ) Bool (Fin 2 → ℝ) Unit where
  note _ _ _ _ := ()
  note_meas := measurable_const

/-- `P = 1`, `S = 0`. -/
noncomputable def blank : Bel (Fin 2) (Fin 2) Unit := ((⟨1, PosDef.one⟩, 0), ())

lemma off_blank (W : Fin 2 → Fin 2 → ℝ) : off W blank = ∑ j, W j ⬝ᵥ W j := by
  unfold off apart mean blank
  simp only [Belief.energy, inv_one, one_mulVec, Matrix.zero_apply, Fin.sum_univ_two, dotProduct, Pi.sub_apply]
  ring

noncomputable def info (H N : ℕ) : ℝ := 2 * Real.log (1 + N * H)

lemma info_pos {H N : ℕ} (hH : 0 < H) (hN : 0 < N) : 0 < info H N :=
  mul_pos two_pos (Real.log_pos (by have : (0 : ℝ) < N * H := mul_pos (Nat.cast_pos.2 hN) (Nat.cast_pos.2 hH); linarith))

lemma room_blank (H N : ℕ) : room (cart H).v 2 (N * H) blank.1.1.1 = info H N := by
  simp only [room, blank, cart, det_one, Real.log_one, inv_one, trace_one, Fintype.card_fin, zero_add, info]
  push_cast; congr 2; ring

/-- The bonus scale for `N` episodes, when the squared weights of the world sum to at most `R`. -/
noncomputable def tuned (R : ℝ) (H N : ℕ) : ℝ := scale H (1 / 2) (R + 2 * info H N) (info H N) N

lemma tuned_pos {R : ℝ} {H N : ℕ} (hR : 0 ≤ R) (hH : 0 < H) (hN : 0 < N) : 0 < tuned R H N :=
  scale_pos (Nat.cast_pos.2 hH) (by norm_num) (by have := info_pos hH hN; positivity) (info_pos hH hN) hN

/-- **All hypotheses hold together**, at every episode length and count, and in every world whose squared weights sum to at most `R`. The
rule: `c` has no error, and `c.agent` freezes `(P, S)` for an episode and takes an action whose target meets the critic's claim. That is a best action,
or one whose target already reaches the clip. -/
theorem frozen_cart {R : ℝ} {H N : ℕ} (hR : 0 ≤ R) (hH : 0 < H) (hN : 0 < N) :
    let M := kdaMemo (cart H) (tuned R H N) (tuned_pos hR hH hN).le noNotes
    (∃ c : Critic (task H) M (rounds hH), ∀ x, c.err x = 0) ∧ ∀ c : Critic (task H) M (rounds hH), (∀ x, c.err x = 0) →
      ∀ W : Fin 2 → Fin 2 → ℝ, ∑ j, W j ⬝ᵥ W j ≤ R → ∀ π : Policy Bool (ℝ × (Fin 2 → ℝ)),
        (real (task H) (world (cart H) W)).ret (0, 0) π Prod.fst 1 (N * H)
            - (real (task H) (world (cart H) W)).ret (0, 0) (c.agent ((0, 0), blank, blank, H)) Prod.fst 1 (N * H) ≤
          H * (3.6 * √(N * (R + 2 * info H N) * info H N) + 2 * info H N) := by
  have J0 := info_pos hH hN
  have h := kda_rate_exact (G := cart H) (τ := task H) (Q := noNotes) (E := rounds hH) (L := 2) (fun _ => measurable_const)
    (β := R + 2 * info H N) (by positivity) J0 hN hH zero_le_two (feat H) blank (room_blank H N).le
  refine ⟨h.1, fun c hc W hW π => h.2 c hc W ?_ π⟩
  rw [off_blank, Fintype.card_fin]; push_cast; linarith

/-- The mean over standard normal worlds, at any episode length and count: a smaller bonus, `scale H (1 / 2) 4 J N`, and `4` in place of
`R + 2 J` under the root. -/
theorem frozen_cart_mean {H N : ℕ} (hH : 0 < H) (hN : 0 < N)
    (c : Critic (task H) (kdaMemo (cart H) (scale H (1 / 2) (Fintype.card (Fin 2) * Fintype.card (Fin 2)) (info H N) N)
      (scale_pos (Nat.cast_pos.2 hH) (by norm_num) (by norm_num) (info_pos hH hN) hN).le noNotes) (rounds hH)) (hc : ∀ x, c.err x = 0)
    (π : (Fin 2 → Fin 2 → ℝ) → Policy Bool (ℝ × (Fin 2 → ℝ))) {D : (Fin 2 → Fin 2 → ℝ) → ℝ} (hD : Integrable D (drawn (cart H) blank (0, 0)))
    (hDle : ∀ W, D W ≤ (real (task H) (world (cart H) W)).ret (0, 0) (π W) Prod.fst 1 (N * H)
      - (real (task H) (world (cart H) W)).ret (0, 0) (c.agent ((0, 0), blank, blank, H)) Prod.fst 1 (N * H)) :
    ∫ W, D W ∂(drawn (cart H) blank (0, 0)) ≤ H * (3.6 * √(N * 4 * info H N) + 2 * info H N) := by
  have J0 := info_pos hH hN
  have h := kda_rate_mean (Nat.cast_pos.2 hH) (by norm_num) J0 hN hH zero_le_two (feat H) blank (room_blank H N).le (by norm_num) c π hD
    fun W => by rw [show visited W c.toClaims ((0, 0), blank, blank, H) (N * H) = 0 by simp [visited, hc], sub_zero]; exact hDle W
  refine h.trans (mul_le_mul_of_nonneg_left (add_le_add ?_ (le_of_eq (by ring))) (Nat.cast_nonneg H))
  have p : (0 : ℝ) ≤ N * 4 * info H N := by positivity
  rw [show (3.6 : ℝ) * √(N * 4 * info H N) = √(3.6 ^ 2 * (N * 4 * info H N)) by
    rw [Real.sqrt_mul (show (0 : ℝ) ≤ 3.6 ^ 2 by norm_num), Real.sqrt_sq (show (0 : ℝ) ≤ 3.6 by norm_num)]]
  refine Real.sqrt_le_sqrt ?_
  have := slack_half
  simp only [Fintype.card_fin]
  rw [show ((2 : ℕ) : ℝ) * ((2 : ℕ) : ℝ) = 4 by norm_num]
  refine mul_le_mul_of_nonneg_right ?_ p
  norm_num at this ⊢; linarith

/-- In numbers: ten million episodes of 10 steps, squared weights up to 4. In each such world no policy beats the rule by more than 0.63 per
episode, out of at most 10. For scale, computed and not proved: where pushing adds 1 to the second outcome and nothing else matters, never
pushing loses 2.3 per episode. -/
theorem frozen_cart_ten_million (c : Critic (task 10) (kdaMemo (cart 10) (tuned 4 10 10000000) (tuned_pos (by norm_num) (by norm_num) (by norm_num)).le
      noNotes) (rounds (H := 10) (by norm_num))) (hc : ∀ x, c.err x = 0) (W : Fin 2 → Fin 2 → ℝ) (hW : ∑ j, W j ⬝ᵥ W j ≤ 4)
    (π : Policy Bool (ℝ × (Fin 2 → ℝ))) :
    (real (task 10) (world (cart 10) W)).ret (0, 0) π Prod.fst 1 (10000000 * 10)
        - (real (task 10) (world (cart 10) W)).ret (0, 0) (c.agent ((0, 0), blank, blank, 10)) Prod.fst 1 (10000000 * 10) ≤ 0.63 * 10000000 := by
  refine ((frozen_cart (R := 4) (H := 10) (N := 10000000) (by norm_num) (by norm_num) (by norm_num)).2 c hc W hW π).trans ?_
  have l1 : info 10 10000000 ≤ 38 := by
    have : Real.log (1 + (10000000 : ℕ) * (10 : ℕ)) ≤ 19 := by
      rw [Real.log_le_iff_le_exp (by positivity)]
      have h2 : Real.exp 19 = Real.exp 1 ^ 19 := by rw [← Real.exp_natCast_mul]; norm_num
      rw [h2]
      refine le_trans ?_ (pow_le_pow_left₀ (by norm_num) exp_one_bounds.1 19)
      norm_num
    unfold info; linarith
  have l0 : 0 < info 10 10000000 := info_pos (by norm_num) (by norm_num)
  generalize info 10 10000000 = x at l0 l1 ⊢
  have l2 : √((10000000 : ℕ) * (4 + 2 * x) * x) ≤ 174400 := by
    refine Real.sqrt_le_iff.2 ⟨by norm_num, ?_⟩
    push_cast; nlinarith
  push_cast at l2 ⊢; linarith

end Cart

section Axioms

#print axioms frozen_loss
#print axioms kda_loss
#print axioms kda_rate
#print axioms claims_loss
#print axioms optimism_path
#print axioms kda_rate_path
#print axioms kda_rate_best_path
#print axioms kda_rate_exact
#print axioms kda_loss_mean
#print axioms kda_rate_mean
#print axioms Cart.frozen_cart
#print axioms Cart.frozen_cart_ten_million
#print axioms Cart.frozen_cart_mean

end Axioms

end Bamdp.Frozen
