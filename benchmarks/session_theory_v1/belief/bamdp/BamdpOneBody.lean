import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Tactic

/-!
# One body, one life: later steps tell what earlier departures were worth

**A side result, not the Bayes-adaptive problem:** no prior, no belief, no worth of finding out.

From `BamdpNoTrap` on, looking and use were followed by the slope of the mean over many lives, with something hidden that differs from life to life. Here is one body and one life. What the agent knows is its weights `x`, what is hidden is which way is up, `g`, and use is the step its weights take.

A stretch: act at `x + w`, `w` drawn afresh, get `g · (x + w) - a |w|² + e`, `e` noise, and step by `η (what came - b) w`, `b` any baseline that goes by the weights and the turns left. Draws are even, `u` each way, `D` ways.

* `step_mean`: wherever the weights are, the mean step is `η u g`.
* `life_eq`: `n` stretches bring `n g · x + u (η |g|² n (n - 1) / 2 - a D n)`.
* `agree_eq`: the products of each step with all steps before it, summed over the life, are `η² u² |g|² n (n - 1) / 2` in the mean.
* `worth_of_looking`: so what departures bring over the life is that sum over `η u`, less their price `a D u n`. No other life or body comes in.
* `pays_iff`: departures pay iff `2 a D < η |g|² (n - 1)`, however small `u` is.

**Reading.** Where use had to be learned, looking could be worth nothing for want of use (`BamdpTrapAtEdge`). Here the way from a departure to the weights is the agent's own step. It is there from the start, so gain and price both go as `u` and that trap is absent. A departure was worth its price if later steps go on the way it went.

## Limits

* The body is flat: `g` is the same wherever the weights are. In a bent one the sum of products says too little and can have the wrong sign (`BamdpBentBody`), and price and bend are one thing, not two as here.
* `η` is set by hand, so use wasn't learned but given.
* Paying is counted against no departures at all. An agent needs the slope in `u`; the two agree here only because the life is linear in `u`.
* What is shown is which way the return rises near the weights. Things worth finding that no small departure shows aren't in it, nor is a memory within the life.
* It is the mean of the reading that is right. One life's reading has noise. By hand, with noise `σ²` in what a stretch brings and at the edge of paying, the reading is about `√2 a u √D / (η σ²)` times its noise, whatever `n` is, `g` being at that edge for each `n`. For a `g` that stays the reading gets better with `n`. This is a limit of this reading, not of the life: the plain rise of the returns told 3 to 10 times more in the reader's runs, if nothing else changes meanwhile. In simulated lives this held where it is about 1 or less; above that it says up to about twice too much.
* `u` is held through the life. How an agent should move `u` by the reading isn't here.
* The slope of a return through the learner's own steps is known (meta-gradients), from memory and not looked up.
-/

namespace BamdpOneBody

open Finset
open scoped RealInnerProductSpace

variable {E S N : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [Fintype S] [Fintype N]

/-- Even draws, `u` each way in `D` ways. -/
structure Draws (q : S → ℝ) (w : S → E) (u D : ℝ) : Prop where
  one : ∑ s, q s = 1
  mean : ∑ s, q s • w s = 0
  each : ∀ v : E, ∑ s, (q s * ⟪v, w s⟫) • w s = u • v
  size : ∑ s, q s * ‖w s‖ ^ 2 = D * u
  even : ∑ s, (q s * ‖w s‖ ^ 2) • w s = 0

/-- Noise with mean nought. -/
structure Noise (p e : N → ℝ) : Prop where
  one : ∑ i, p i = 1
  mean : ∑ i, p i * e i = 0

/-- What a stretch brings. -/
def got (g : E) (a : ℝ) (x w : E) (e : ℝ) : ℝ := ⟪g, x + w⟫ - a * ‖w‖ ^ 2 + e

/-- The step the weights take. -/
def step (g : E) (a η b : ℝ) (x w : E) (e : ℝ) : E := (η * (got g a x w e - b)) • w

/-- The mean of what `n` stretches bring, from weights `x`. -/
def life (q : S → ℝ) (w : S → E) (p e : N → ℝ) (g : E) (a η : ℝ) (b : ℕ → E → ℝ) : ℕ → E → ℝ
  | 0, _ => 0
  | n + 1, x => ∑ s, ∑ i, q s * p i *
      (got g a x (w s) (e i) + life q w p e g a η b n (x + step g a η (b n x) x (w s) (e i)))

/-- The mean of the products of each step with all before it; `z` is the sum of the steps so far. -/
def agree (q : S → ℝ) (w : S → E) (p e : N → ℝ) (g : E) (a η : ℝ) (b : ℕ → E → ℝ) :
    ℕ → E → E → ℝ
  | 0, _, _ => 0
  | n + 1, x, z => ∑ s, ∑ i, q s * p i *
      (⟪z, step g a η (b n x) x (w s) (e i)⟫ +
        agree q w p e g a η b n (x + step g a η (b n x) x (w s) (e i))
          (z + step g a η (b n x) x (w s) (e i)))

variable {q : S → ℝ} {w : S → E} {p e : N → ℝ} {u D : ℝ}

/-- The mean of a constant, over draw and noise. -/
lemma const (hq : Draws q w u D) (hp : Noise p e) (c : ℝ) : ∑ s, ∑ i, q s * p i * c = c := by
  simp_rw [← sum_mul, ← mul_sum, hp.one, mul_one, hq.one, one_mul]

/-- The mean of what a stretch brings. -/
theorem got_mean (hq : Draws q w u D) (hp : Noise p e) (g : E) (a : ℝ) (x : E) :
    ∑ s, ∑ i, q s * p i * got g a x (w s) (e i) = ⟪g, x⟫ - a * D * u := by
  have h1 : ∀ s, ∑ i, q s * p i * got g a x (w s) (e i)
      = q s * ⟪g, x⟫ + ⟪g, q s • w s⟫ - a * (q s * ‖w s‖ ^ 2) := by
    intro s
    have : ∀ i, q s * p i * got g a x (w s) (e i)
        = p i * (q s * (⟪g, x⟫ + ⟪g, w s⟫ - a * ‖w s‖ ^ 2)) + q s * (p i * e i) := by
      intro i; simp only [got, inner_add_right]; ring
    simp_rw [this, sum_add_distrib, ← sum_mul, ← mul_sum, hp.one, hp.mean, inner_smul_right]
    ring
  simp_rw [h1, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, ← inner_sum, hq.one,
    hq.mean, hq.size, inner_zero_right]
  ring

/-- **The mean step is `η u g` wherever the weights are and whatever the baseline.** -/
theorem step_mean (hq : Draws q w u D) (hp : Noise p e) (g : E) (a η b : ℝ) (x : E) :
    ∑ s, ∑ i, (q s * p i) • step g a η b x (w s) (e i) = (η * u) • g := by
  have h1 : ∀ s, ∑ i, (q s * p i) • step g a η b x (w s) (e i)
      = (η * (⟪g, x⟫ - b)) • (q s • w s) + η • ((q s * ⟪g, w s⟫) • w s)
        - (η * a) • ((q s * ‖w s‖ ^ 2) • w s) := by
    intro s
    have h2 : ∑ i, q s * p i * (η * (got g a x (w s) (e i) - b))
        = q s * (η * (⟪g, x⟫ + ⟪g, w s⟫ - a * ‖w s‖ ^ 2 - b)) := by
      have : ∀ i, q s * p i * (η * (got g a x (w s) (e i) - b))
          = p i * (q s * (η * (⟪g, x⟫ + ⟪g, w s⟫ - a * ‖w s‖ ^ 2 - b)))
            + q s * η * (p i * e i) := by
        intro i; simp only [got, inner_add_right]; ring
      simp_rw [this, sum_add_distrib, ← sum_mul, ← mul_sum, hp.one, hp.mean]
      ring
    simp_rw [step, smul_smul]
    rw [← sum_smul, h2, ← add_smul, ← sub_smul]
    congr 1; ring
  simp_rw [h1, sum_sub_distrib, sum_add_distrib, ← smul_sum, hq.mean, hq.each, hq.even, smul_zero,
    zero_add, sub_zero, smul_smul]

/-- The mean of the product of a step with anything fixed. -/
lemma along (hq : Draws q w u D) (hp : Noise p e) (g : E) (a η b : ℝ) (x z : E) :
    ∑ s, ∑ i, q s * p i * ⟪z, step g a η b x (w s) (e i)⟫ = η * u * ⟪z, g⟫ := by
  simp_rw [← inner_smul_right, ← inner_sum]
  rw [step_mean hq hp, inner_smul_right]

/-- **What `n` stretches of one life bring.** -/
theorem life_eq (hq : Draws q w u D) (hp : Noise p e) (g : E) (a η : ℝ) (b : ℕ → E → ℝ) (n : ℕ) :
    ∀ x, life q w p e g a η b n x
      = n * ⟪g, x⟫ + u * (η * ‖g‖ ^ 2 * (n * (n - 1) / 2) - a * D * n) := by
  induction n with
  | zero => intro x; simp [life]
  | succ n ih =>
    intro x
    have h : ∀ s i, q s * p i * (got g a x (w s) (e i)
          + life q w p e g a η b n (x + step g a η (b n x) x (w s) (e i)))
        = q s * p i * got g a x (w s) (e i)
          + n * (q s * p i * ⟪g, step g a η (b n x) x (w s) (e i)⟫)
          + q s * p i * (n * ⟪g, x⟫
            + u * (η * ‖g‖ ^ 2 * (n * (n - 1) / 2) - a * D * n)) := by
      intro s i; rw [ih, inner_add_right]; ring
    simp_rw [life, h, sum_add_distrib, ← mul_sum (a := (n : ℝ))]
    rw [got_mean hq hp, along hq hp, const hq hp, real_inner_self_eq_norm_sq]
    push_cast; ring

/-- **How far steps agree with those before them, over one life.** -/
theorem agree_eq (hq : Draws q w u D) (hp : Noise p e) (g : E) (a η : ℝ) (b : ℕ → E → ℝ) (n : ℕ) :
    ∀ x z, agree q w p e g a η b n x z
      = n * (η * u) * ⟪z, g⟫ + (η * u) ^ 2 * ‖g‖ ^ 2 * (n * (n - 1) / 2) := by
  induction n with
  | zero => intro x z; simp [agree]
  | succ n ih =>
    intro x z
    have h : ∀ s i, q s * p i * (⟪z, step g a η (b n x) x (w s) (e i)⟫
          + agree q w p e g a η b n (x + step g a η (b n x) x (w s) (e i))
              (z + step g a η (b n x) x (w s) (e i)))
        = q s * p i * ⟪z, step g a η (b n x) x (w s) (e i)⟫
          + n * (η * u) * (q s * p i * ⟪g, step g a η (b n x) x (w s) (e i)⟫)
          + q s * p i * (n * (η * u) * ⟪z, g⟫
            + (η * u) ^ 2 * ‖g‖ ^ 2 * (n * (n - 1) / 2)) := by
      intro s i; rw [ih, inner_add_left, real_inner_comm g (step _ _ _ _ _ _ _)]; ring
    simp_rw [agree, h, sum_add_distrib, ← mul_sum (a := (n : ℝ) * (η * u))]
    rw [along hq hp, along hq hp, const hq hp, real_inner_self_eq_norm_sq]
    push_cast; ring

/-- **What departures bring over the life is read off the life itself.** -/
theorem worth_of_looking (hq : Draws q w u D) (hp : Noise p e) (g : E) (a : ℝ) {η : ℝ}
    (b : ℕ → E → ℝ) (n : ℕ) (x : E) (hη : η ≠ 0) (hu : u ≠ 0) :
    life q w p e g a η b n x - n * ⟪g, x⟫
      = agree q w p e g a η b n x 0 / (η * u) - a * D * u * n := by
  rw [life_eq hq hp, agree_eq hq hp, inner_zero_left]
  field_simp
  ring

/-- **Whether they pay doesn't hang on how small they are.** -/
theorem pays_iff (hq : Draws q w u D) (hp : Noise p e) (g : E) (a η : ℝ)
    (b : ℕ → E → ℝ) {n : ℕ} (x : E) (hn : 0 < n) (hu : 0 < u) :
    n * ⟪g, x⟫ < life q w p e g a η b n x ↔ 2 * a * D < η * ‖g‖ ^ 2 * (n - 1) := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have e1 : life q w p e g a η b n x
      = n * ⟪g, x⟫ + u * n / 2 * (η * ‖g‖ ^ 2 * (n - 1) - 2 * a * D) := by
    rw [life_eq hq hp]; ring
  have hc : 0 < u * n / 2 := by positivity
  rw [e1, lt_add_iff_pos_right, mul_pos_iff_of_pos_left hc, sub_pos]

end BamdpOneBody

#print axioms BamdpOneBody.step_mean
#print axioms BamdpOneBody.life_eq
#print axioms BamdpOneBody.agree_eq
#print axioms BamdpOneBody.worth_of_looking
#print axioms BamdpOneBody.pays_iff
