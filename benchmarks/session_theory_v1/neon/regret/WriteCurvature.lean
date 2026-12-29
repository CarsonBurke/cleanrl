import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Analysis.Calculus.Taylor
import Mathlib.Tactic

/-!
# Second-order cost of losing part of a memory

Item 275. The finite state X can be the full public history in a finite
process. At a fixed history a scalar shift of command mean changes the
next row's law. The reward of a fixed row does not change. For a raw
Gaussian command the last section verifies the one-step premise for any
finite observation channel, with rewards and writes defined on its
recorded outcomes.

* `Process.loss_eq` prices all deviations at the visits they cause.
* `Process.expansion` keeps both repairs to the quadratic use formula.
* `Process.cubic` bounds the remainder at pointwise stationary means.

A line through a recurrent memory defines one mean deviation at every
fixed history. Derivatives of these deviations must include the writes.
The body is held fixed in this comparison. A conditional forecast
at the observed memory can have a different derivative if the memory
itself carries news about which body is present (item 278).
-/

namespace WriteCurvature
open Filter Topology Finset
noncomputable section

/-- First derivative and negative second derivative at zero. -/
def Jet (f : ℝ → ℝ) (p k : ℝ) : Prop :=
  ∃ df : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt f (df t) t) ∧ df 0 = p ∧
    HasDerivAt df (-k) 0

namespace Jet
variable {f g : ℝ → ℝ} {p q k l : ℝ}

theorem const (c : ℝ) : Jet (fun _ => c) 0 0 := by
  refine ⟨fun _ => 0, Eventually.of_forall (fun t => hasDerivAt_const t c), rfl, ?_⟩
  simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)

theorem add (hf : Jet f p k) (hg : Jet g q l) :
    Jet (fun t => f t + g t) (p + q) (k + l) := by
  obtain ⟨df, hf, pf, kf⟩ := hf
  obtain ⟨dg, hg, pg, kg⟩ := hg
  refine ⟨fun t => df t + dg t, ?_, by simp [pf, pg], ?_⟩
  · filter_upwards [hf, hg] with t ht hu using ht.add hu
  · rw [neg_add]
    exact kf.add kg

theorem mul (hf : Jet f p k) (hg : Jet g q l) :
    Jet (fun t => f t * g t) (p * g 0 + f 0 * q)
      (k * g 0 + f 0 * l - 2 * p * q) := by
  obtain ⟨df, hf, pf, kf⟩ := hf
  obtain ⟨dg, hg, pg, kg⟩ := hg
  refine ⟨fun t => df t * g t + f t * dg t, ?_, by simp [pf, pg], ?_⟩
  · filter_upwards [hf, hg] with t ht hu using ht.mul hu
  · have h := (kf.mul hg.self_of_nhds).add (hf.self_of_nhds.mul kg)
    rw [pf, pg] at h
    convert h using 1
    ring

theorem scale (c : ℝ) (hf : Jet f p k) :
    Jet (fun t => c * f t) (c * p) (c * k) := by
  simpa using (const c).mul hf

/-- Composition for a scalar write, in coordinates centred at the old value. -/
theorem comp (hf : Jet f p k) (hg : Jet g q l) (h0 : g 0 = 0) :
    Jet (fun t => f (g t)) (p * q) (k * q ^ 2 + p * l) := by
  obtain ⟨df, hf, pf, kf⟩ := hf
  obtain ⟨dg, hg, pg, kg⟩ := hg
  have hlim : Tendsto g (𝓝 0) (𝓝 0) := by
    simpa only [h0] using hg.self_of_nhds.continuousAt.tendsto
  refine ⟨fun t => df (g t) * dg t, ?_, by simp [h0, pf, pg], ?_⟩
  · filter_upwards [hlim.eventually hf, hg] with t ht hu using ht.comp t hu
  · have h := (kf.comp_of_eq 0 hg.self_of_nhds h0.symm).mul kg
    simp only [Function.comp_apply, h0, pf, pg] at h
    convert h using 1 <;> first | rfl | ring

theorem sum {ι : Type*} (s : Finset ι) {F : ι → ℝ → ℝ} {P K : ι → ℝ}
    (h : ∀ i ∈ s, Jet (F i) (P i) (K i)) :
    Jet (fun t => ∑ i ∈ s, F i t) (∑ i ∈ s, P i) (∑ i ∈ s, K i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using const 0
  | @insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact (h i (Finset.mem_insert_self i s)).add
      (ih (fun j hj => h j (Finset.mem_insert_of_mem hj)))

theorem deriv_zero (hf : Jet f p k) : deriv f 0 = p := by
  obtain ⟨df, h, h0, _⟩ := hf
  exact h.self_of_nhds.deriv.trans h0

theorem iterated_two (hf : Jet f p k) : iteratedDeriv 2 f 0 = -k := by
  obtain ⟨df, h, _, h'⟩ := hf
  have he : deriv f =ᶠ[𝓝 (0 : ℝ)] df := h.mono fun _ ht => ht.deriv
  rw [show 2 = Nat.succ 1 by rfl, iteratedDeriv_succ, iteratedDeriv_one]
  exact (h'.congr_of_eventuallyEq he).deriv

theorem sub (hf : Jet f p k) (hg : Jet g q l) :
    Jet (fun t => f t - g t) (p - q) (k - l) := by
  simpa only [neg_one_mul, sub_eq_add_neg] using hf.add (hg.scale (-1))

end Jet

/-- The next index can encode a pair (issued command, consequence)
when the issued command is finite. -/
structure Process (X : Type*) [Fintype X] where
  start : X → ℝ
  start_nn : ∀ x, 0 ≤ start x
  start_sum : ∑ x, start x = 1
  row : ℕ → X → X → ℝ → ℝ
  row_nn : ∀ i x y t, 0 ≤ row i x y t
  row_sum : ∀ i x t, ∑ y, row i x y t = 1
  pay : ℕ → X → X → ℝ

namespace Process
variable {X : Type*} [Fintype X] (P : Process X)

abbrev Shift (X : Type*) := ℕ → X → ℝ

def visits (m : Shift X) : ℕ → X → ℝ
  | 0 => P.start
  | i + 1 => fun y => ∑ x, visits m i x * P.row i x y (m i x)

theorem visits_nn (m : Shift X) (i : ℕ) (x : X) : 0 ≤ P.visits m i x := by
  induction i generalizing x with
  | zero => exact P.start_nn _
  | succ i ih => exact sum_nonneg fun _ _ => mul_nonneg (ih _) (P.row_nn ..)

theorem visits_sum (m : Shift X) (i : ℕ) : ∑ x, P.visits m i x = 1 := by
  induction i with
  | zero => exact P.start_sum
  | succ i ih =>
    simp only [visits]
    rw [sum_comm]
    simp only [← mul_sum, P.row_sum, mul_one, ih]

def immediate (i : ℕ) (x : X) (u : ℝ) : ℝ :=
  ∑ y, P.row i x y u * P.pay i x y

def life (n : ℕ) (m : Shift X) : ℝ :=
  ∑ i ∈ range n, ∑ x, P.visits m i x * P.immediate i x (m i x)

/-- Continue under the old program for k turns, starting at time i. -/
def old : ℕ → ℕ → X → ℝ
  | 0, _ => fun _ => 0
  | k+1, i => fun x => P.immediate i x 0 + ∑ y, P.row i x y 0 * old k (i+1) y

def V (n i : ℕ) : X → ℝ := P.old (n-i) i

/-- One change now, followed by the original program. -/
def Q (n i : ℕ) (x : X) (u : ℝ) : ℝ :=
  P.immediate i x u + ∑ y, P.row i x y u * P.V n (i+1) y

theorem Q_zero {n i : ℕ} (hi : i < n) (x : X) : P.Q n i x 0 = P.V n i x := by
  unfold Q V
  rw [show n - i = n - (i+1) + 1 by omega, old]

private theorem flow (m : Shift X) (n i : ℕ) :
    ∑ x, P.visits m i x * P.Q n i x (m i x) =
    (∑ x, P.visits m i x * P.immediate i x (m i x)) +
      ∑ y, P.visits m (i+1) y * P.V n (i+1) y := by
  simp only [Q, mul_add, sum_add_distrib, visits, mul_sum, sum_mul, mul_assoc]
  congr 1
  rw [sum_comm]

/-- Telescope at the changed visits, including the terminal anchor. -/
private theorem telescope (m : Shift X) (n : ℕ) :
    (∑ i ∈ range n, ∑ x, P.visits m i x * (P.Q n i x 0 - P.Q n i x (m i x))) =
    (∑ x, P.start x * P.V n 0 x) - P.life n m := by
  let b (i : ℕ) := ∑ x, P.visits m i x * P.V n i x
  calc
    _ = ∑ i ∈ range n, (b i - b (i+1) -
          ∑ x, P.visits m i x * P.immediate i x (m i x)) := by
      apply sum_congr rfl
      intro i hi
      simp only [mul_sub, sum_sub_distrib, Q_zero P (mem_range.mp hi), P.flow]
      unfold b
      ring
    _ = _ := by
      have hb : b n = 0 := by simp [b, V, old]
      rw [sum_sub_distrib, sum_range_sub', hb, sub_zero]
      rfl

theorem loss_eq (m : Shift X) (n : ℕ) :
    P.life n 0 - P.life n m =
      ∑ i ∈ range n, ∑ x, P.visits m i x * (P.Q n i x 0 - P.Q n i x (m i x)) := by
  have h := P.telescope 0 n
  simp only [Pi.zero_apply, sub_self, mul_zero, sum_const_zero] at h
  rw [P.telescope, ← sub_eq_zero.mp h.symm]

/-- Perturb the initial memory in a fixed direction. At a fixed history
the displacement of the command mean has first derivative -v and
second derivative u. -/
structure Change (X : Type*) where
  m : ℝ → Shift X
  zero : m 0 = 0
  v : Shift X
  u : Shift X
  smooth : ∀ i x, Jet (fun t => m t i x) (-v i x) (-u i x)

/-- Derivative of the probability of arriving at this history. -/
def visitRate (b : Change X) (i : ℕ) (x : X) : ℝ :=
  deriv (fun t => P.visits (b.m t) i x) 0

private theorem visit_jet (b : Change X)
    (hr : ∀ i x y, ∃ p k, Jet (P.row i x y) p k)
    (i : ℕ) (x : X) :
    ∃ k, Jet (fun t => P.visits (b.m t) i x) (P.visitRate b i x) k := by
  induction i generalizing x with
  | zero =>
    simp only [visitRate, visits, deriv_const']
    exact ⟨_, Jet.const (P.start x)⟩
  | succ i ih =>
    have h (y : X) : ∃ p k, Jet
        (fun t => P.visits (b.m t) i y * P.row i y x (b.m t i y)) p k := by
      obtain ⟨_, hy⟩ := ih y
      obtain ⟨_, _, hx⟩ := hr i y x
      exact ⟨_, _, hy.mul (hx.comp (b.smooth i y) (by simp [b.zero]))⟩
    choose a c hh using h
    have he := Jet.sum univ (fun y _ => hh y)
    refine ⟨∑ y, c y, ?_⟩
    unfold visitRate
    simp only [visits]
    rw [he.deriv_zero]
    exact he

private theorem loss_jet (b : Change X) {n i : ℕ} {x : X} {g H : ℝ}
    (hr : ∀ j y z, ∃ p k, Jet (P.row j y z) p k)
    (hq : Jet (P.Q n i x) g H) :
    Jet (fun t => P.visits (b.m t) i x * (P.Q n i x 0 - P.Q n i x (b.m t i x)))
      (P.visits 0 i x * (g * b.v i x))
      (-(P.visits 0 i x * (H * b.v i x ^ 2 - g * b.u i x) +
        2 * P.visitRate b i x * g * b.v i x)) := by
  obtain ⟨_, hd⟩ := P.visit_jet b hr i x
  have h := hd.mul ((Jet.const (P.Q n i x 0)).sub
    (hq.comp (b.smooth i x) (by simp [b.zero])))
  simp only [b.zero, Pi.zero_apply, sub_self, mul_zero, zero_add] at h
  convert h using 1 <;> ring

/-- Exact slope and negative second derivative of the program's pay.
In addition to the positive use term at a local maximum, the bend
contains a term for curvature of the write and one for changed visits.
On an unmerged prefix with positive mass this rate is its mass times
the derivative of its log likelihood. When histories merge the scores
are averaged conditional on the current state. -/
theorem expansion (b : Change X) (n : ℕ) (g H : Shift X)
    (hr : ∀ j y z, ∃ p k, Jet (P.row j y z) p k)
    (hq : ∀ i < n, ∀ x, Jet (P.Q n i x) (g i x) (H i x)) :
    Jet (fun t => P.life n (b.m t))
      (-(∑ i ∈ range n, ∑ x, P.visits 0 i x * (g i x * b.v i x)))
      (∑ i ∈ range n, ∑ x, (P.visits 0 i x * (H i x * b.v i x ^ 2 - g i x * b.u i x)
        + 2 * P.visitRate b i x * g i x * b.v i x)) := by
  have h := Jet.sum (range n) (fun i hi =>
    Jet.sum univ (fun x _ => P.loss_jet b hr (hq i (mem_range.mp hi) x)))
  have ht := (Jet.const (P.life n 0)).sub h
  simp only [← P.loss_eq, sub_sub_cancel, sum_neg_distrib, zero_sub, neg_neg] at ht
  exact ht

theorem stationary (b : Change X) (n : ℕ) (H : Shift X)
    (hr : ∀ j y z, ∃ p k, Jet (P.row j y z) p k)
    (hq : ∀ i < n, ∀ x, Jet (P.Q n i x) 0 (H i x)) :
    Jet (fun t => P.life n (b.m t)) 0
      (∑ i ∈ range n, ∑ x, P.visits 0 i x * (H i x * b.v i x ^ 2)) := by
  simpa using P.expansion b n 0 H hr hq

end Process

/-- Taylor's theorem at a stationary command mean. -/
theorem local_taylor {q : ℝ → ℝ} {H c w : ℝ}
    (hs : Jet q 0 H) (hd : ContDiff ℝ 3 q)
    (h3 : ∀ z ∈ Set.uIcc 0 w, |iteratedDeriv 3 q z| ≤ c) :
    |q 0 - q w - H * w ^ 2 / 2| ≤ c * |w| ^ 3 / 6 := by
  by_cases hw : 0 = w
  · rw [← hw]
    simp
  have hu := uniqueDiffOn_uIcc hw
  have hmem : (0 : ℝ) ∈ Set.uIcc 0 w := Set.left_mem_uIcc
  have h1 : iteratedDerivWithin 1 q (Set.uIcc 0 w) 0 = 0 := by
    rw [iteratedDerivWithin_eq_iteratedDeriv hu
      (hd.contDiffAt.of_le (by norm_num)) hmem, iteratedDeriv_one, hs.deriv_zero]
  have h2 : iteratedDerivWithin 2 q (Set.uIcc 0 w) 0 = -H := by
    rw [iteratedDerivWithin_eq_iteratedDeriv hu
      (hd.contDiffAt.of_le (by norm_num)) hmem, hs.iterated_two]
  obtain ⟨z, hz, ht⟩ := taylor_mean_remainder_lagrange_iteratedDeriv
    (n := 2) hw hd.contDiffOn
  have hz' := h3 z ⟨hz.1.le, hz.2.le⟩
  rw [taylorWithinEval_succ, taylorWithinEval_succ, taylor_within_zero_eval, h1, h2] at ht
  norm_num [Nat.factorial] at ht
  rw [show q 0 - q w - H * w ^ 2 / 2 =
        -(iteratedDeriv 3 q z * w ^ 3 / 6) by linarith,
    abs_neg, abs_div, abs_mul, abs_pow, abs_of_pos (by norm_num : (0:ℝ) < 6)]
  gcongr

/-- A finite change w is approximated by the signed lost direction -v.
Both have size at most Lr, and the nonlinear part is second-order. -/
theorem local_cost {q : ℝ → ℝ} {H c w v h r L B : ℝ}
    (hs : Jet q 0 H) (hd : ContDiff ℝ 3 q)
    (hc : 0 ≤ c) (h3 : ∀ z ∈ Set.uIcc 0 w, |iteratedDeriv 3 q z| ≤ c)
    (hH : 0 ≤ H) (hh : H ≤ h)
    (hw : |w| ≤ L * r) (hv : |v| ≤ L * r) (hb : |w + v| ≤ B * r ^ 2 / 2) :
    |q 0 - q w - H * v ^ 2 / 2| ≤ r ^ 3 * (c * L ^ 3 / 6 + h * L * B / 2) := by
  have hm : |w - v| ≤ 2 * (L * r) := by linarith [abs_sub w v]
  have ht := local_taylor hs hd h3
  have h1 : |q 0 - q w - H * w ^ 2 / 2| ≤ c * (L * r) ^ 3 / 6 := by
    refine ht.trans ?_
    gcongr
  have hpos := hH.trans hh
  have hb' := (abs_nonneg _).trans hb
  have h2 : |(H / 2) * (w + v) * (w - v)| ≤ h / 2 * (B * r ^ 2 / 2) * (2 * (L * r)) := by
    rw [abs_mul, abs_mul, abs_of_nonneg (by positivity : 0 ≤ H / 2)]
    gcongr
  rw [show q 0 - q w - H * v ^ 2 / 2 =
    q 0 - q w - H * w ^ 2 / 2 + (H / 2) * (w + v) * (w - v) by ring]
  exact (abs_add_le ..).trans ((add_le_add h1 h2).trans_eq (by ring))

section Affinity
variable {X : Type*} [Fintype X] {p q : X → ℝ}

/-- Affinity of two probability tables. It avoids division by
probabilities of histories that cannot occur. -/
def affinity (p q : X → ℝ) : ℝ := ∑ x, √(p x) * √(q x)

theorem affinity_le (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1) : affinity p q ≤ 1 := by
  simpa [affinity, hp1, hq1] using Real.sum_sqrt_mul_sqrt_le univ hp hq

theorem affinity_step {f g : X → X → ℝ}
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (hf : ∀ x y, 0 ≤ f x y) (hg : ∀ x y, 0 ≤ g x y) :
    ∑ x, √(p x) * √(q x) * affinity (f x) (g x) ≤
      affinity (fun y => ∑ x, p x * f x y) (fun y => ∑ x, q x * g x y) := by
  simp only [affinity, mul_sum]
  rw [sum_comm]
  refine sum_le_sum fun y _ => ?_
  have hs := Real.sum_sqrt_mul_sqrt_le univ
    (fun x => mul_nonneg (hp x) (hf x y)) (fun x => mul_nonneg (hq x) (hg x y))
  refine le_trans ?_ hs
  apply le_of_eq
  refine sum_congr rfl fun x _ => ?_
  rw [Real.sqrt_mul (hp x), Real.sqrt_mul (hq x)]
  ring

theorem l1_sq (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1) :
    (∑ x, |p x - q x|) ^ 2 ≤ 8 * (1 - affinity p q) := by
  have he (x : X) : |p x - q x| =
      |√(p x) - √(q x)| * (√(p x) + √(q x)) := by
    rw [← abs_of_nonneg (show 0 ≤ √(p x) + √(q x) by positivity), ← abs_mul,
      mul_comm, ← sq_sub_sq, Real.sq_sqrt (hp x), Real.sq_sqrt (hq x)]
  have ha : ∑ x, |√(p x) - √(q x)| ^ 2 = 2 * (1 - affinity p q) := by
    simp only [sq_abs, sub_sq, Real.sq_sqrt (hp _), Real.sq_sqrt (hq _),
      sum_add_distrib, sum_sub_distrib, hp1, hq1, mul_assoc, ← mul_sum, affinity]
    ring
  have hb : ∑ x, (√(p x) + √(q x)) ^ 2 ≤ 4 := by
    have hu := affinity_le hp hq hp1 hq1
    simp only [add_sq, Real.sq_sqrt (hp _), Real.sq_sqrt (hq _),
      sum_add_distrib, hp1, hq1, mul_assoc, ← mul_sum]
    unfold affinity at hu
    linarith
  simp_rw [he]
  refine (sum_mul_sq_le_sq_mul_sq ..).trans ?_
  rw [ha]
  have h := sub_nonneg.mpr (affinity_le hp hq hp1 hq1)
  calc
    _ ≤ 2 * (1 - affinity p q) * 4 := mul_le_mul_of_nonneg_left hb (by positivity)
    _ = _ := by ring

/-- For nonnegative use the oscillation is bounded by M, not 2M. -/
theorem weighted_change (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1)
    {f : X → ℝ} {M : ℝ} (hf : ∀ x, 0 ≤ f x) (hm : ∀ x, f x ≤ M) :
    |(∑ x, p x * f x) - ∑ x, q x * f x| ≤ (∑ x, |p x - q x|) * (M / 2) := by
  have he : (∑ x, p x * f x) - ∑ x, q x * f x =
      ∑ x, (p x - q x) * (f x - M / 2) := by
    simp only [mul_sub, sub_mul, sum_sub_distrib, ← sum_mul, hp1, hq1]
    ring
  rw [he, sum_mul]
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun x _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith [hf x], by linarith [hm x]⟩)
    (abs_nonneg _)

end Affinity

namespace Process
variable {X : Type*} [Fintype X] (P : Process X)

/-- Uniform one-step losses of affinity add along a life, even with
different histories after a change. -/
theorem prefix_affinity (m : Shift X) (n : ℕ) (a : ℕ → ℝ)
    (ha : ∀ i < n, 0 ≤ a i)
    (hk : ∀ i < n, ∀ x,
      1 - affinity (fun y => P.row i x y (m i x)) (fun y => P.row i x y 0) ≤ a i) :
    1 - affinity (P.visits m n) (P.visits 0 n) ≤ ∑ i ∈ range n, a i := by
  induction n with
  | zero =>
    simp only [visits, affinity, ← sq, Real.sq_sqrt (P.start_nn _), P.start_sum,
      sub_self, range_zero, sum_empty, le_rfl]
  | succ i ih =>
    have h0 := P.visits_nn m i
    have h1 := P.visits_nn 0 i
    have hlo := affinity_step h0 h1 (fun x y => P.row_nn i x y (m i x))
      (fun x y => P.row_nn i x y 0)
    have hle := affinity_le h0 h1 (P.visits_sum m i) (P.visits_sum 0 i)
    have hhi : affinity (P.visits m i) (P.visits 0 i) * (1 - a i) ≤
        affinity (P.visits m (i+1)) (P.visits 0 (i+1)) := by
      refine le_trans ?_ hlo
      rw [affinity, sum_mul]
      exact sum_le_sum (fun x _ => mul_le_mul_of_nonneg_left
        (by linarith [hk i (Nat.lt_succ_self _) x]) (by positivity))
    specialize ih (fun j hj => ha j (by omega)) (fun j hj => hk j (by omega))
    rw [sum_range_succ]
    nlinarith [mul_le_mul_of_nonneg_right hle (ha i (Nat.lt_succ_self _))]

/-- This is a one-row condition on the distribution after a change w.
Its scale is the standard deviation for a Gaussian command. -/
def SmoothRow (σ : ℝ) : Prop :=
  ∀ i x w, 1 - affinity (fun y => P.row i x y w) (fun y => P.row i x y 0) ≤
      w ^ 2 / (8 * σ ^ 2)

theorem prefix_l1 (m : Shift X) (i : ℕ) {σ r : ℝ} (L : ℕ → ℝ)
    (hs : 0 < σ) (hr : 0 ≤ r) (hk : P.SmoothRow σ)
    (hm : ∀ j < i, ∀ x, |m j x| ≤ L j * r) :
    ∑ x, |P.visits m i x - P.visits 0 i x| ≤ r * √(∑ j ∈ range i, L j ^ 2) / σ := by
  have h := P.prefix_affinity m i (fun j => (L j * r) ^ 2 / (8 * σ ^ 2))
    (fun _ _ => by positivity) (fun j hj x => (hk j x (m j x)).trans (by
      rw [← sq_abs (m j x)]
      gcongr
      exact hm j hj x))
  have h2 := l1_sq (P.visits_nn m i) (P.visits_nn 0 i)
    (P.visits_sum m i) (P.visits_sum 0 i)
  have h3 := h2.trans (mul_le_mul_of_nonneg_left h (by norm_num))
  apply le_of_sq_le_sq _ (by positivity)
  refine h3.trans_eq ?_
  simp only [mul_pow, ← sum_div, ← sum_mul]
  rw [div_pow, mul_pow, Real.sq_sqrt (by positivity)]
  field_simp

/-- All bounds are on the actual change of the command mean at the
same prefix, its linearisation, and the old continuation. -/
structure Bounds (P : Process X) (n : ℕ) (m v H : Shift X) (r : ℝ)
    (L B h c : ℕ → ℝ) : Prop where
  mean : ∀ i < n, ∀ x, |m i x| ≤ L i * r
  tangent : ∀ i < n, ∀ x, |v i x| ≤ L i * r
  write : ∀ i < n, ∀ x, |m i x + v i x| ≤ B i * r ^ 2 / 2
  smooth : ∀ i < n, ∀ x, ContDiff ℝ 3 (P.Q n i x)
  stationary : ∀ i < n, ∀ x, Jet (P.Q n i x) 0 (H i x)
  curvature : ∀ i < n, ∀ x, 0 ≤ H i x ∧ H i x ≤ h i
  third_nn : ∀ i < n, 0 ≤ c i
  third : ∀ i < n, ∀ x, ∀ z ∈ Set.uIcc 0 (m i x), |iteratedDeriv 3 (P.Q n i x) z| ≤ c i

private theorem one_turn {n i : ℕ} {σ r : ℝ} {m v H : Shift X} {L B h c : ℕ → ℝ}
    (hs : 0 < σ) (hr : 0 ≤ r) (hk : P.SmoothRow σ)
    (b : Bounds P n m v H r L B h c) (hi : i < n) :
    |(∑ x, P.visits m i x * (P.Q n i x 0 - P.Q n i x (m i x))) -
      ∑ x, P.visits 0 i x * (H i x * v i x ^ 2 / 2)| ≤
      r ^ 3 * (c i * L i ^ 3 / 6 + h i * L i * B i / 2 +
        h i * L i ^ 2 * √(∑ j ∈ range i, L j ^ 2) / (4 * σ)) := by
  let f (x : X) := H i x * v i x ^ 2 / 2
  have hn (x : X) : 0 ≤ f x :=
    div_nonneg (mul_nonneg (b.curvature i hi x).1 (sq_nonneg _)) (by norm_num)
  have hm (x : X) : f x ≤ h i * (L i * r) ^ 2 / 2 := by
    unfold f
    refine div_le_div_of_nonneg_right (mul_le_mul (b.curvature i hi x).2 ?_
      (sq_nonneg _) ((b.curvature i hi x).1.trans (b.curvature i hi x).2)) (by norm_num)
    rw [← sq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) (b.tangent i hi x) 2
  have ha := weighted_change (P.visits_sum m i) (P.visits_sum 0 i) hn hm
  have hv := P.prefix_l1 m i L hs hr hk (fun j hj => b.mean j (hj.trans hi))
  have hn' : 0 ≤ h i * (L i * r) ^ 2 / 2 := by
    have hz : Nonempty X := by
      by_contra! hx
      have ht := P.start_sum
      simp at ht
    obtain ⟨x⟩ := hz
    exact (hn x).trans (hm x)
  have hv' := ha.trans (mul_le_mul_of_nonneg_right hv (div_nonneg hn' (by norm_num)))
  refine (abs_sub_le _ (∑ x, P.visits m i x * f x) _).trans ?_
  have he : |(∑ x, P.visits m i x * (P.Q n i x 0 - P.Q n i x (m i x))) -
      ∑ x, P.visits m i x * f x| ≤ r ^ 3 * (c i * L i ^ 3 / 6 + h i * L i * B i / 2) := by
    rw [← sum_sub_distrib]
    refine (abs_sum_le_sum_abs ..).trans ?_
    have hl (x : X) := local_cost (b.stationary i hi x) (b.smooth i hi x) (b.third_nn i hi)
      (b.third i hi x) (b.curvature i hi x).1 (b.curvature i hi x).2 (b.mean i hi x)
      (b.tangent i hi x) (b.write i hi x)
    conv_rhs => rw [← one_mul (r ^ 3 * _), ← P.visits_sum m i, sum_mul]
    refine sum_le_sum fun x _ => ?_
    rw [← mul_sub, abs_mul, abs_of_nonneg (P.visits_nn m i x)]
    exact mul_le_mul_of_nonneg_left (hl x) (P.visits_nn m i x)
  exact (add_le_add he hv').trans_eq (by ring)

/-- The full finite-life remainder. The third part is the cost of
replacing the changed visits by the original visits. -/
theorem cubic {n : ℕ} {σ r : ℝ} {m v H : Shift X} {L B h c : ℕ → ℝ}
    (hs : 0 < σ) (hr : 0 ≤ r) (hk : P.SmoothRow σ)
    (b : Bounds P n m v H r L B h c) :
    |P.life n 0 - P.life n m -
      (∑ i ∈ range n, ∑ x, P.visits 0 i x * (H i x * v i x ^ 2)) / 2| ≤
      r ^ 3 * ∑ i ∈ range n, (c i * L i ^ 3 / 6 + h i * L i * B i / 2 +
        h i * L i ^ 2 * √(∑ j ∈ range i, L j ^ 2) / (4 * σ)) := by
  rw [P.loss_eq, sum_div, ← sum_sub_distrib, mul_sum]
  refine (abs_sum_le_sum_abs ..).trans (sum_le_sum fun i hi => ?_)
  have hu := P.one_turn hs hr hk b (mem_range.mp hi)
  simp only [← mul_div_assoc, ← sum_div] at hu
  exact hu

end Process

section Gaussian
open MeasureTheory ProbabilityTheory
open scoped NNReal

/-- Cauchy-Schwarz for three integrable densities with r² = p q.
No positivity away from zero is required. -/
private theorem integral_affinity {p q r : ℝ → ℝ}
    (hp : Integrable p) (hq : Integrable q) (hr : Integrable r)
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (he : ∀ x, r x ^ 2 = p x * q x) :
    (∫ x, r x) ≤ √(∫ x, p x) * √(∫ x, q x) := by
  have h (t : ℝ) : 2 * t * (∫ x, r x) ≤ (∫ x, p x) + t ^ 2 * (∫ x, q x) := by
    rw [← integral_const_mul, ← integral_const_mul, ← integral_add hp (hq.const_mul _)]
    refine integral_mono (hr.const_mul _) (hp.add (hq.const_mul _)) fun x => ?_
    rcases (hq0 x).eq_or_lt with hx | hx
    · have h0 : r x = 0 := sq_eq_zero_iff.mp (by rw [he, ← hx, mul_zero])
      rw [h0, ← hx]
      linarith [hp0 x]
    · apply le_of_mul_le_mul_right _ hx
      nlinarith [sq_nonneg (r x - t * q x), he x]
  rw [← Real.sqrt_mul (integral_nonneg hp0)]
  rcases (integral_nonneg hq0).eq_or_lt with hz | hz
  · by_contra! hb
    have hpos := (Real.sqrt_nonneg _).trans_lt hb
    have hu := h (((∫ x, p x) + 1) / (2 * ∫ x, r x))
    rw [← hz, mul_zero] at hu
    field_simp at hu
    linarith
  · apply Real.le_sqrt_of_sq_le
    have hu := h ((∫ x, r x) / ∫ x, q x)
    field_simp at hu
    linarith

private theorem gaussian_midpoint (w : ℝ) (v : ℝ≥0) (x : ℝ) :
    (Real.exp (-w ^ 2 / (8 * v)) * gaussianPDFReal (w/2) v x) ^ 2 =
      gaussianPDFReal w v x * gaussianPDFReal 0 v x := by
  simp only [gaussianPDFReal]
  have aux (c a b d e : ℝ) (h : a + b + (a + b) = d + e) :
      (Real.exp a * (c * Real.exp b)) ^ 2 = c * Real.exp d * (c * Real.exp e) := by
    rw [mul_left_comm, ← Real.exp_add, mul_pow, sq (Real.exp _), ← Real.exp_add, h,
      Real.exp_add]
    ring
  apply aux
  ring

/-- A scalar Gaussian command (mean shift w, variance σ²) followed
by any fixed finite observation kernel has at least the affinity of
the two raw command laws. The observation may include rounded commands. -/
theorem gaussian_channel {X : Type*} [Fintype X] (w : ℝ) (v : ℝ≥0) (hv : v ≠ 0)
    (k : X → ℝ → ℝ) (km : ∀ y, Measurable (k y)) (kn : ∀ y x, 0 ≤ k y x)
    (ks : ∀ x, ∑ y, k y x = 1) :
    1 - affinity (fun y => ∫ x, k y x * gaussianPDFReal w v x)
      (fun y => ∫ x, k y x * gaussianPDFReal 0 v x) ≤ w ^ 2 / (8 * v) := by
  have hi (y : X) (a : ℝ) : Integrable (fun x => k y x * gaussianPDFReal a v x) := by
    refine (integrable_gaussianPDFReal a v).bdd_mul (c := 1)
      (km y).aestronglyMeasurable (ae_of_all _ fun x => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (kn y x)]
    exact (single_le_sum (f := fun z => k z x) (fun z _ => kn z x)
      (mem_univ y)).trans_eq (ks x)
  let e := Real.exp (-w ^ 2 / (8 * v))
  have hj (y : X) : (∫ x, e * (k y x * gaussianPDFReal (w/2) v x)) ≤
      √(∫ x, k y x * gaussianPDFReal w v x) * √(∫ x, k y x * gaussianPDFReal 0 v x) := by
    refine integral_affinity (hi y w) (hi y 0) ((hi y (w/2)).const_mul e)
      (fun x => mul_nonneg (kn y x) (gaussianPDFReal_nonneg ..))
      (fun x => mul_nonneg (kn y x) (gaussianPDFReal_nonneg ..)) (fun x => ?_)
    rw [mul_left_comm, mul_pow, gaussian_midpoint]
    ring
  have h := sum_le_sum (s := univ) (fun y _ => hj y)
  rw [← integral_finsetSum univ (fun y _ => (hi y (w/2)).const_mul e)] at h
  simp only [← mul_sum, ← sum_mul, ks, one_mul, integral_const_mul,
    integral_gaussianPDFReal_eq_one _ hv, mul_one] at h
  simp only [affinity]
  unfold e at h
  have ht := (Real.add_one_le_exp _).trans h
  rw [neg_div, neg_add_eq_sub] at ht
  exact sub_le_comm.mpr ht

/-- Each row is obtained by first shifting an existing Gaussian command,
then applying a mean-independent observation kernel. -/
theorem smooth_gaussian {X : Type*} [Fintype X] (P : Process X)
    (σ : ℝ) (hs : 0 < σ) (k : ℕ → X → X → ℝ → ℝ)
    (km : ∀ i x y, Measurable (k i x y)) (kn : ∀ i x y a, 0 ≤ k i x y a)
    (ks : ∀ i x a, ∑ y, k i x y a = 1)
    (hp : ∀ i x y w, P.row i x y w =
      ∫ a, k i x y a * gaussianPDFReal w ⟨σ ^ 2, sq_nonneg σ⟩ a) :
    P.SmoothRow σ := by
  intro i x w
  simp_rw [hp]
  exact gaussian_channel w ⟨σ ^ 2, sq_nonneg σ⟩ (by
    intro h
    have hh := congrArg (fun z : ℝ≥0 => (z : ℝ)) h
    exact (sq_pos_of_ne_zero hs.ne').ne' hh) (k i x) (km i x) (kn i x) (ks i x)

end Gaussian
end
end WriteCurvature

#print axioms WriteCurvature.Process.loss_eq
#print axioms WriteCurvature.Process.expansion
#print axioms WriteCurvature.Process.stationary
#print axioms WriteCurvature.Process.cubic
#print axioms WriteCurvature.gaussian_channel
#print axioms WriteCurvature.smooth_gaussian
