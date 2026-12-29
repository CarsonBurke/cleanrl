import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Tactic

/-!
# A bit that predicts the next row and forgets lasting pay

Item 286. A fixed hidden sign B and the current independent sign X
are fair. The next row repeats X, includes an independent fresh sign,
and pays a sign equal to B with probability 1-u. Conditional on B the
pay flips are independent. A known blank can separate the paying rows
if the current observation is free at the time of prediction.

A bit with any finite history induces a channel w(b,x), the conditional
probability of writing true. Optimizing over all such channels also
covers any given recursive writer. Everything still accessible at
forecast time must fit in the bit. The two exhibited channels need
only the latest paying row.

All logs are natural. The reported squared risks are excess over a
reader told B. Risk against realized k-row pay also includes the same
conditional variance 4 k u (1-u) for both readers.
-/

namespace NextRowBit
open Real
noncomputable section

abbrev Channel := Bool → Bool → ℝ
def Valid (w : Channel) := ∀ b x, 0 ≤ w b x ∧ w b x ≤ 1

def key : Channel := fun _ x => if x then 1 else 0
def flipKey : Channel := fun _ x => if x then 0 else 1
def latest (u : ℝ) : Channel := fun b _ => if b then 1 - u else u

def average (f : Bool → Bool → ℝ) :=
  (f false false + f false true + f true false + f true true) / 4

/-- Chance of bit true conditional on repeated sign x and next pay y.
The fresh sign on the next row is independent and cancels. -/
def after (w : Channel) (u : ℝ) (x y : Bool) :=
  (1 - u) * w y x + u * w (!y) x

def chance (q : ℝ) (z : Bool) := if z then q else 1 - q

/-- Joint mass of bit z and the two nontrivial next-row entries. -/
def joint (w : Channel) (u : ℝ) (x y z : Bool) :=
  (chance (w y x) z * (1 - u) + chance (w (!y) x) z * u) / 4

theorem joint_eq (w : Channel) (u : ℝ) (x y z : Bool) :
    joint w u x y z = chance (after w u x y) z / 4 := by
  cases z <;> simp [joint, after, chance] <;> ring

theorem after_mean (w : Channel) (u : ℝ) : average (after w u) = average w := by
  simp [average, after]
  ring

theorem after_valid {w : Channel} (hw : Valid w) {u : ℝ} (h : 0 < u) (h' : u < 1)
    (x y : Bool) : 0 ≤ after w u x y ∧ after w u x y ≤ 1 := by
  unfold after
  have hp := sub_pos.mpr h'
  constructor
  · exact add_nonneg (mul_nonneg hp.le (hw y x).1) (mul_nonneg h.le (hw (!y) x).1)
  · linarith [mul_le_mul_of_nonneg_left (hw y x).2 hp.le,
      mul_le_mul_of_nonneg_left (hw (!y) x).2 h.le]

/-- Expected log likelihood gain over a reader without the bit. On
positive-mass triples the log ratio for the next row is the log ratio
for the bit by Bayes' rule. Zero-mass triples contribute zero. -/
def gain (w : Channel) (u : ℝ) :=
  ∑ x, ∑ y, ∑ z, joint w u x y z *
    (log (chance (after w u x y) z) - log (chance (average w) z))

theorem gain_eq (w : Channel) (u : ℝ) :
    gain w u = binEntropy (average w) - average (fun x y => binEntropy (after w u x y)) := by
  have split (v p : ℝ) :
      (∑ z, chance v z / 4 * (log (chance v z) - log (chance p z))) =
        (-binEntropy v - v * log p - (1 - v) * log (1 - p)) / 4 := by
    simp [chance, binEntropy]
    ring
  rw [gain]
  simp_rw [joint_eq, split]
  simp only [Fintype.sum_bool, average, binEntropy, log_inv, after, Bool.not_false, Bool.not_true]
  ring

theorem key_gain (u : ℝ) : gain key u = log 2 := by
  have he (x y : Bool) : after key u x y = if x then 1 else 0 := by
    cases x <;> simp [after, key]
  have hf : average key = 2⁻¹ := by norm_num [average, key]
  rw [gain_eq, hf, binEntropy_two_inv]
  simp [average, he]

theorem key_valid : Valid key := by
  intro b x
  cases x <;> simp [key]

theorem latest_valid {u : ℝ} (h : 0 < u) (h' : u < 1) : Valid (latest u) := by
  intro b x
  cases b <;> simp [latest] <;> constructor <;> linarith

private theorem rigid {a b u : ℝ} (ha : 0 ≤ a ∧ a ≤ 1) (hb : 0 ≤ b ∧ b ≤ 1)
    (hu : 0 < u) (hu' : u < 1) (h : binEntropy ((1-u)*a+u*b) = 0) :
    (a = 0 ∧ b = 0) ∨ (a = 1 ∧ b = 1) := by
  have hv := sub_pos.mpr hu'
  rcases binEntropy_eq_zero.mp h with h | h
  · left
    exact ⟨(mul_eq_zero.mp (le_antisymm (by linarith [mul_nonneg hu.le hb.1])
        (mul_nonneg hv.le ha.1))).resolve_left hv.ne',
      (mul_eq_zero.mp (le_antisymm (by linarith [mul_nonneg hv.le ha.1])
        (mul_nonneg hu.le hb.1))).resolve_left hu.ne'⟩
  · right
    have hl := mul_nonneg hv.le (sub_nonneg.mpr ha.2)
    have hr := mul_nonneg hu.le (sub_nonneg.mpr hb.2)
    exact ⟨(sub_eq_zero.mp ((mul_eq_zero.mp (le_antisymm (by linarith) hl)).resolve_left hv.ne')).symm,
      (sub_eq_zero.mp ((mul_eq_zero.mp (le_antisymm (by linarith) hr)).resolve_left hu.ne')).symm⟩

/-- Full support of the future pay noise rules out using either bit
value to encode a second distinction inside a fixed value of X. -/
theorem optimal_iff {w : Channel} (hw : Valid w) {u : ℝ} (hu : 0 < u) (hu' : u < 1) :
    gain key u ≤ gain w u ↔ w = key ∨ w = flipKey := by
  rw [key_gain, gain_eq]
  constructor
  · intro hg
    have hn (x y : Bool) : 0 ≤ binEntropy (after w u x y) :=
      binEntropy_nonneg (after_valid hw hu hu' x y).1 (after_valid hw hu hu' x y).2
    have hm : average w = 2⁻¹ := by
      apply binEntropy_eq_log_two.mp
      apply le_antisymm binEntropy_le_log_two
      linarith [show 0 ≤ average (fun x y => binEntropy (after w u x y)) from
        div_nonneg (add_nonneg (add_nonneg (add_nonneg (hn _ _) (hn _ _)) (hn _ _))
          (hn _ _)) (by norm_num)]
    rw [hm, binEntropy_two_inv] at hg
    unfold average at hg hm
    have h0 : binEntropy (after w u false false) = 0 := by
      linarith [hn false false, hn false true, hn true false, hn true true]
    have h1 : binEntropy (after w u true false) = 0 := by
      linarith [hn false false, hn false true, hn true false, hn true true]
    have hz := rigid (hw false false) (hw true false) hu hu' h0
    have ht := rigid (hw false true) (hw true true) hu hu' h1
    rcases hz with ⟨h₁,h₂⟩ | ⟨h₁,h₂⟩ <;> rcases ht with ⟨h₃,h₄⟩ | ⟨h₃,h₄⟩
    · linarith
    · left; funext b x; cases b <;> cases x <;> simp [key, h₁, h₂, h₃, h₄]
    · right; funext b x; cases b <;> cases x <;> simp [flipKey, h₁, h₂, h₃, h₄]
    · linarith
  · rintro (rfl | rfl)
    · rw [← gain_eq, key_gain]
    · have he (x y : Bool) : after flipKey u x y = if x then 0 else 1 := by
        cases x <;> simp [after, flipKey]
      have hf : average flipKey = 2⁻¹ := by norm_num [average, flipKey]
      rw [hf, binEntropy_two_inv]
      simp [average, he]

def target (k u : ℝ) (b : Bool) := if b then k * (1 - 2 * u) else -(k * (1 - 2 * u))

/-- Mean square about the conditional mean given the hidden sign.
Any irreducible future pay noise has already been removed. -/
def risk (w : Channel) (k u : ℝ) (g : Bool → ℝ) := average fun b x =>
  (1 - w b x) * (g false - target k u b) ^ 2 + w b x * (g true - target k u b) ^ 2

theorem winner_risk {w : Channel} (hw : Valid w) {u : ℝ} (hu : 0 < u) (hu' : u < 1)
    (hs : gain key u ≤ gain w u) (k : ℝ) (g : Bool → ℝ) :
    risk w k u g = k ^ 2 * (1 - 2*u) ^ 2 + ((g false) ^ 2 + (g true) ^ 2) / 2 := by
  rcases (optimal_iff hw hu hu').mp hs with rfl | rfl <;>
    simp [risk, average, key, flipKey, target] <;> ring

def reader (k u : ℝ) (z : Bool) := (1 - 2*u) * target k u z

theorem latest_risk (u k : ℝ) (g : Bool → ℝ) :
    risk (latest u) k u g = 4*u*(1-u) * (k ^ 2 * (1-2*u) ^ 2) +
      ((g false - reader k u false) ^ 2 + (g true - reader k u true) ^ 2) / 2 := by
  simp [risk, average, latest, reader, target]
  ring

/-- A family with one-bit risk at most one on the paid quantity,
although every one-bit next-row winner incurs at least k²/4. -/
theorem separation {w : Channel} (hw : Valid w) {k : ℝ} (hk : 1 ≤ k)
    (hs : gain key (1 / (4*k^2)) ≤ gain w (1 / (4*k^2))) (g : Bool → ℝ) :
    let u := 1 / (4*k^2)
    k^2 / 4 ≤ risk w k u g ∧ Valid (latest u) ∧ risk (latest u) k u (reader k u) ≤ 1 := by
  let u := 1 / (4*k^2)
  have hk' : 0 < k := by linarith
  have hu : 0 < u := by unfold u; positivity
  have hq : u ≤ 1 / 4 := by
    unfold u
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  have hu' : u < 1 := by linarith
  refine ⟨?_, latest_valid hu hu', ?_⟩
  · rw [winner_risk hw hu hu' hs]
    nlinarith [mul_le_mul_of_nonneg_left (show 1/4 ≤ (1-2*u)^2 by nlinarith)
      (sq_nonneg k), sq_nonneg (g false), sq_nonneg (g true)]
  · rw [latest_risk]
    have he : 4 * u * k ^ 2 = 1 := by unfold u; field_simp
    have ha : 0 ≤ 1 - u := by linarith
    have hb : (1 - 2*u)^2 ≤ 1 := by nlinarith
    calc
      _ = 4*u*k^2 * ((1-u)*(1-2*u)^2) := by ring
      _ ≤ 1 := by rw [he, one_mul]; nlinarith [mul_le_mul_of_nonneg_left hb ha]

end
end NextRowBit

#print axioms NextRowBit.joint_eq
#print axioms NextRowBit.gain_eq
#print axioms NextRowBit.key_gain
#print axioms NextRowBit.optimal_iff
#print axioms NextRowBit.winner_risk
#print axioms NextRowBit.latest_risk
#print axioms NextRowBit.separation
