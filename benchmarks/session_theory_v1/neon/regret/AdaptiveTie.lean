import Mathlib.Tactic

/-!
# Transfer of evidence when the next question depends on the past

There are two laws of the lived rows. At each node they can forecast
different distributions. The next question, the memory state, the
stopping time and the final difference d between the two predictions
are functions of the actual history. Nodes have positive affinity.
Individual outcomes may have zero probability under either law.

The quantity carried down each branch is the product a of conditional
affinities. With H = -log a the posterior weight w satisfies
E[exp(H) sqrt(w (1-w))] = sqrt(p (1-p)), p the initial probability.

Only the cost of not knowing which law applies is charged here. Further
uncertainty within each law is common to both readers.
-/

namespace AdaptiveTie
open Finset Real
noncomputable section

def amp (w : ℝ) := √(w * (1 - w))
def Valid (w : ℝ) := 0 ≤ w ∧ w ≤ 1

theorem amp_sq {w : ℝ} (h : Valid w) : amp w ^ 2 = w * (1 - w) :=
  sq_sqrt (mul_nonneg h.1 (sub_nonneg.mpr h.2))

theorem amp_le {w : ℝ} (h : Valid w) : amp w ≤ 1 / 2 := by
  nlinarith [amp_sq h, sq_nonneg (w - 1 / 2)]

structure Row (X : Type*) [Fintype X] where
  p : X → ℝ
  q : X → ℝ
  hp : ∀ x, 0 ≤ p x
  hq : ∀ x, 0 ≤ q x
  sumP : ∑ x, p x = 1
  sumQ : ∑ x, q x = 1

variable {X : Type*} [Fintype X]

namespace Row
variable (r : Row X)

def aff := ∑ x, √(r.p x) * √(r.q x)
def mass (w : ℝ) (x : X) := (1 - w) * r.p x + w * r.q x
def post (w : ℝ) (x : X) := w * r.q x / r.mass w x

theorem mass_sum (w : ℝ) : ∑ x, r.mass w x = 1 := by
  simp only [mass, sum_add_distrib, ← mul_sum, r.sumP, r.sumQ]
  ring

theorem mass_nn {w : ℝ} (h : Valid w) (x : X) : 0 ≤ r.mass w x :=
  add_nonneg (mul_nonneg (sub_nonneg.mpr h.2) (r.hp _)) (mul_nonneg h.1 (r.hq _))

theorem post_valid {w : ℝ} (h : Valid w) (x : X) : Valid (r.post w x) := by
  rcases (r.mass_nn h x).eq_or_lt with hz | hm
  · simp [Valid, post, ← hz]
  · exact ⟨div_nonneg (mul_nonneg h.1 (r.hq _)) hm.le,
      (div_le_one hm).mpr (le_add_of_nonneg_left (mul_nonneg (sub_nonneg.mpr h.2) (r.hp _)))⟩

theorem posterior_mass {w : ℝ} (h : Valid w) (x : X) :
    r.mass w x * r.post w x = w * r.q x := by
  rcases (r.mass_nn h x).eq_or_lt with hz | hm
  · rw [← hz, zero_mul]
    have hu := mul_nonneg (sub_nonneg.mpr h.2) (r.hp x)
    unfold mass at hz
    linarith [mul_nonneg h.1 (r.hq x)]
  · exact mul_div_cancel₀ _ hm.ne'

theorem posterior_amp {w : ℝ} (h : Valid w) (x : X) :
    r.mass w x * amp (r.post w x) = amp w * (√(r.p x) * √(r.q x)) := by
  have he : r.mass w x * (1 - r.post w x) = (1 - w) * r.p x := by
    rw [mul_sub, mul_one, r.posterior_mass h]
    unfold mass
    ring
  have hn := r.mass_nn h x
  have hp := r.hp x
  have hq := r.hq x
  apply (sq_eq_sq₀ (by unfold amp; positivity) (by unfold amp; positivity)).mp
  rw [mul_pow, mul_pow, mul_pow, amp_sq (r.post_valid h x), amp_sq h, sq_sqrt hp, sq_sqrt hq]
  calc
    _ = (r.mass w x * r.post w x) * (r.mass w x * (1 - r.post w x)) := by ring
    _ = _ := by rw [r.posterior_mass h, he]; ring

theorem one_step {w : ℝ} (h : Valid w) :
    (∑ x, r.mass w x * amp (r.post w x)) = amp w * r.aff := by
  simp only [r.posterior_amp h, ← mul_sum, aff]

end Row

/-- A branch may finish at any node. Each child has its own subsequent
row laws. No fixed terminal depth or independence across rows is used. -/
inductive Course (X : Type*) [Fintype X] where
  | finish (d : ℝ)
  | observe (r : Row X) (ha : 0 < r.aff) (next : X → Course X)

namespace Course

/-- Test a property of the terminal forecast difference d and the
affinity product a on every branch of the supplied course. -/
def All (test : ℝ → ℝ → Prop) : Course X → ℝ → Prop
  | finish d, a => test d a
  | observe r _ next, a => ∀ x, (next x).All test (a * r.aff)

/-- Average a terminal quantity f(d,w,a) at the probability w of the
second law and accumulated affinity a. -/
def avg (f : ℝ → ℝ → ℝ → ℝ) : Course X → ℝ → ℝ → ℝ
  | finish d, w, a => f d w a
  | observe r _ next, w, a =>
    ∑ x, r.mass w x * (next x).avg f (r.post w x) (a * r.aff)

variable (T : Course X)

theorem preserve {w a : ℝ} (h : Valid w) (ha : 0 < a) :
    T.avg (fun _ p b => amp p / b) w a = amp w / a := by
  induction T generalizing w a with
  | finish => rfl
  | observe r hr next ih =>
    rw [avg]
    simp_rw [fun x => ih x (r.post_valid h x) (mul_pos ha hr)]
    simp only [← mul_div_assoc, ← sum_div, r.one_step h]
    field_simp

def cost (d w _ : ℝ) := d ^ 2 * (w * (1 - w))
def inverse (d _ a : ℝ) := 1 / (a * d) ^ 2

/-- The law-uncertainty charge is the excess MSE relative to the
reader told the law. The conditional means can depend on the record. -/
theorem split (u v w z : ℝ) :
    (1 - w) * (z - u) ^ 2 + w * (z - v) ^ 2 =
      cost (v - u) w 1 + (z - ((1 - w) * u + w * v)) ^ 2 := by
  unfold cost
  ring

/-- The same upper bound holds on any collection of terminal histories
where d² times the affinity is bounded by B. Elsewhere the original
squared error must still be paid. -/
theorem upper {w a B : ℝ} (h : Valid w) (ha : 0 < a) (hb : 0 ≤ B)
    (f : ℝ → ℝ → ℝ → ℝ)
    (hs : T.All (fun d b => ∀ p, Valid p → f d p b ≤ cost d p b ∧
      (0 < f d p b → d ^ 2 * b ≤ B)) a) :
    T.avg f w a ≤ (B / 2) * (amp w / a) := by
  induction T generalizing w a with
  | finish d =>
    obtain ⟨hc, hd⟩ := hs w h
    rw [avg]
    rcases le_or_gt (f d w a) 0 with h0 | h0
    · exact h0.trans (by unfold amp; positivity)
    specialize hd h0
    refine hc.trans ?_
    unfold cost
    rw [← amp_sq h]
    have hn : 0 ≤ amp w := sqrt_nonneg _
    have hl := mul_le_mul_of_nonneg_right (amp_le h) hn
    have hm := mul_le_mul_of_nonneg_right hd hn
    field_simp
    nlinarith [mul_le_mul_of_nonneg_left hl (mul_nonneg (sq_nonneg d) ha.le)]
  | observe r hr next ih =>
    rw [avg]
    calc
      _ ≤ ∑ x, r.mass w x * (B / 2 * (amp (r.post w x) / (a * r.aff))) :=
        sum_le_sum fun x _ => mul_le_mul_of_nonneg_left
          (ih x (r.post_valid h x) (mul_pos ha hr) (hs x)) (r.mass_nn h x)
      _ = _ := by
        simp only [mul_left_comm (r.mass w _) (B / 2), ← mul_sum, ← mul_div_assoc,
          ← sum_div, r.one_step h]
        field_simp

private theorem linear_bound {w a : ℝ} (h : Valid w) (ha : 0 < a)
    (hn : T.All (fun d _ => d ≠ 0) a) (t : ℝ) :
    2 * t * (amp w / a) ≤ T.avg cost w a + t ^ 2 * T.avg inverse w a := by
  induction T generalizing w a with
  | finish d =>
    have hd : d ≠ 0 := hn
    rw [avg, avg, cost, inverse, ← amp_sq h]
    have he : 2 * t * (amp w / a) = 2 * (d * amp w) * (t / (a * d)) := by field_simp
    rw [he]
    have ht := sq_nonneg (d * amp w - t / (a * d))
    rw [sub_sq, mul_pow, div_pow] at ht
    rw [← mul_div_assoc (t ^ 2) 1, mul_one]
    linarith
  | observe r hr next ih =>
    rw [avg, avg, mul_sum, ← sum_add_distrib]
    have he : 2 * t * (amp w / a) =
        ∑ x, r.mass w x * (2 * t * (amp (r.post w x) / (a * r.aff))) := by
      simp only [mul_left_comm (r.mass w _) (2 * t), ← mul_sum, ← mul_div_assoc,
        ← sum_div, r.one_step h]
      field_simp
    rw [he]
    refine sum_le_sum fun x _ => ?_
    refine (mul_le_mul_of_nonneg_left
      (ih x (r.post_valid h x) (mul_pos ha hr) (hn x)) (r.mass_nn h x)).trans_eq ?_
    ring

private theorem inverse_pos {w a : ℝ} (h : Valid w) (ha : 0 < a)
    (hn : T.All (fun d _ => d ≠ 0) a) :
    0 < T.avg inverse w a := by
  induction T generalizing w a with
  | finish d =>
    have hd : d ≠ 0 := hn
    rw [avg, inverse]
    positivity
  | observe r hr next ih =>
    rw [avg]
    have hx (x : X) := ih x (r.post_valid h x) (mul_pos ha hr) (hn x)
    have he : 0 < ∑ x, r.mass w x := by rw [r.mass_sum]; norm_num
    have hsome : ∃ x, 0 < r.mass w x := by
      by_contra! hall
      exact (not_lt.mpr (sum_nonpos fun x _ => hall x)) he
    obtain ⟨x, hpos⟩ := hsome
    exact sum_pos' (fun y _ => mul_nonneg (r.mass_nn h y) (hx y).le)
      ⟨x, mem_univ x, mul_pos hpos (hx x)⟩

/-- An adaptive converse. The factor paired with the risk is the
expected inverse square of a times d, not the inverse of its mean. -/
theorem lower {p : ℝ} (h : Valid p) (hn : T.All (fun d _ => d ≠ 0) 1) :
    p * (1 - p) ≤ T.avg cost p 1 * T.avg inverse p 1 := by
  have hv := T.inverse_pos h zero_lt_one hn
  have ht := T.linear_bound h zero_lt_one hn (amp p / T.avg inverse p 1)
  rw [← amp_sq h]
  field_simp at ht
  linarith


private theorem all_mono {P Q : ℝ → ℝ → Prop} {a : ℝ}
    (h : T.All P a) (g : ∀ d b, P d b → Q d b) : T.All Q a := by
  induction T generalizing a with
  | finish d => exact g d a h
  | observe _ _ _ ih => exact fun x => ih x (h x)

private theorem avg_const_of {f : ℝ → ℝ → ℝ → ℝ} {c w a : ℝ}
    (h : T.All (fun d b => ∀ t, f d t b = c) a) : T.avg f w a = c := by
  induction T generalizing w a with
  | finish => exact h w
  | observe r _ next ih =>
    rw [avg]
    simp_rw [fun x => ih x (w := r.post w x) (h x)]
    rw [← sum_mul, r.mass_sum, one_mul]

/-- For fixed test separation and deterministic accumulated affinity,
the exponents of affinity in the lower and upper bounds differ by two
versus one. Both are attained, see the two experiments below. -/
theorem fixed {p d a : ℝ} (h : Valid p) (ha : 0 < a)
    (hs : T.All (fun u b => u = d ∧ b = a) 1) :
    p * (1 - p) * d ^ 2 * a ^ 2 ≤ T.avg cost p 1 ∧
    T.avg cost p 1 ≤ amp p / 2 * d ^ 2 * a := by
  constructor
  · by_cases hd : d = 0
    · have hz : T.avg cost p 1 = 0 := by
        apply T.avg_const_of
        exact T.all_mono hs fun u b hu t => by simp [cost, hu.1, hd]
      simp [hz, hd]
    · have hb := T.lower h (T.all_mono hs fun u _ hu => hu.1 ▸ hd)
      have hi : T.avg inverse p 1 = 1 / (a * d) ^ 2 := by
        apply T.avg_const_of
        exact T.all_mono hs fun u b hu _ => by simp [inverse, hu.1, hu.2]
      rw [hi, ← mul_div_assoc, mul_one] at hb
      have hl := (le_div_iff₀ (by positivity : 0 < (a * d) ^ 2)).mp hb
      convert hl using 1
      ring
  · have hu := T.upper h zero_lt_one (by positivity : 0 ≤ d ^ 2 * a) cost
      (T.all_mono hs fun u b hu _ _ => ⟨le_rfl, fun _ => by rw [hu.1, hu.2]⟩)
    exact hu.trans_eq (by ring)

end Course

namespace Row

/-- Excess squared risk of one row with even prior and unit separation. -/
def charge (r : Row X) :=
  ∑ x, r.mass (1 / 2) x * Course.cost 1 (r.post (1 / 2) x) 1

theorem charge_eq (r : Row X) :
    r.charge = ∑ x, r.p x * r.q x / (2 * (r.p x + r.q x)) := by
  apply sum_congr rfl
  intro x _
  have hp := r.hp x
  have hq := r.hq x
  rcases (add_nonneg hp hq).eq_or_lt with h | h
  · have he : r.p x = 0 := by linarith
    have hf : r.q x = 0 := by linarith
    simp [mass, he, hf]
  · have hm : 0 < r.mass (1 / 2) x := by unfold mass; linarith
    unfold Course.cost post
    field_simp
    unfold mass
    ring

def symmetric (u : ℝ) (h : Valid u) : Row Bool where
  p x := if x then u else 1 - u
  q x := if x then 1 - u else u
  hp x := by cases x <;> simp [h.1, h.2]
  hq x := by cases x <;> simp [h.1, h.2]
  sumP := by simp
  sumQ := by simp

theorem symmetric_eq {u : ℝ} (h : Valid u) :
    (symmetric u h).aff ^ 2 = 4 * (u * (1 - u)) ∧
    (symmetric u h).charge = u * (1 - u) := by
  constructor
  · have he : (symmetric u h).aff = 2 * √u * √(1 - u) := by
      simp [aff, symmetric]
      ring
    rw [he, mul_pow, mul_pow, sq_sqrt h.1, sq_sqrt (sub_nonneg.mpr h.2)]
    ring
  · rw [charge_eq]
    simp [symmetric]
    ring

/-- A common erasure and two observations identifying the law. -/
def erasure (a : ℝ) (h : Valid a) : Row (Fin 3) where
  p := ![a, 1 - a, 0]
  q := ![a, 0, 1 - a]
  hp x := by fin_cases x <;> simp [h.1, h.2]
  hq x := by fin_cases x <;> simp [h.1, h.2]
  sumP := by simp [Fin.sum_univ_three]
  sumQ := by simp [Fin.sum_univ_three]

theorem erasure_eq {a : ℝ} (h : Valid a) (ha : 0 < a) :
    (erasure a h).aff = a ∧ (erasure a h).charge = a / 4 := by
  constructor
  · simp [aff, erasure, Fin.sum_univ_three, Real.mul_self_sqrt h.1]
  · rw [charge_eq]
    simp [erasure, Fin.sum_univ_three]
    field_simp
    ring

/-- For every positive affinity the two experiments attain both ends
of the fixed-affinity bounds for p = 1/2 and d = 1. -/
theorem sharp {a : ℝ} (ha : 0 < a) (ha' : a ≤ 1) :
    (∃ r : Row Bool, r.aff = a ∧ r.charge = a ^ 2 / 4) ∧
    (∃ r : Row (Fin 3), r.aff = a ∧ r.charge = a / 4) := by
  refine ⟨?_, erasure a ⟨ha.le, ha'⟩, erasure_eq _ ha⟩
  let u := (1 - √(1 - a ^ 2)) / 2
  have he := sq_sqrt (show 0 ≤ 1 - a ^ 2 by nlinarith)
  have hf := sqrt_nonneg (1 - a ^ 2)
  have hu : Valid u := by unfold Valid u; constructor <;> nlinarith
  have hq : u * (1 - u) = a ^ 2 / 4 := by unfold u; nlinarith
  obtain ⟨hs, hc⟩ := symmetric_eq hu
  have hp : 0 ≤ (symmetric u hu).aff := sum_nonneg fun _ _ => by positivity
  refine ⟨symmetric u hu, (sq_eq_sq₀ hp ha.le).mp ?_, hc.trans hq⟩
  linarith
end Row
end
end AdaptiveTie

#print axioms AdaptiveTie.Row.one_step
#print axioms AdaptiveTie.Course.split
#print axioms AdaptiveTie.Course.preserve
#print axioms AdaptiveTie.Course.upper
#print axioms AdaptiveTie.Course.lower
#print axioms AdaptiveTie.Course.fixed
#print axioms AdaptiveTie.Row.sharp
