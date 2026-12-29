import Mathlib.Tactic
import Mathlib.Analysis.Complex.Norm

/-!
# Which fluctuations can cross a chain of momentum updates?

Fix a single mode, a constant preconditioner and unit coupling. Write
q(t+1) = (1+β-g)q(t) - β q(t-1) + g y(t)
and y(t) = α u(t) + (1-α)y(t-1). The child's output is u, its copy
is y, and the parent's output is q. A sinusoid has x = 1 - cos ω and
s = sin ω. The two complex equalities in 'harmonic' are the recurrences
on their complex amplitudes, after cancellation of the common phase.

These are steady frequency gains. Transients, noise across modes and
nonstationary adaptive gains are separate questions.
-/

namespace CopyGain
open Complex Filter Topology
noncomputable section

def den (β g x : ℝ) := g^2 + 2*((1-β)^2 - (1+β)*g)*x + 4*β*x^2

def smoothing (α : ℝ) := 2*(1-α)/α^2

def joint (β g α x : ℝ) := den β g x * (1 + smoothing α * x)

/-- No harmonic has amplitude gain greater than one. -/
def Safe (β g α : ℝ) := ∀ x : ℝ, 0 ≤ x → x ≤ 2 → g^2 ≤ joint β g α x

/-- Exact input/output relation without dividing by a frequency response. -/
theorem harmonic (β g α x s : ℝ) (u y q : ℂ) (ha : 0 < α)
    (circle : s^2 = x*(2-x))
    (copy : (⟨α+(1-α)*x, (1-α)*s⟩ : ℂ) * y = (α : ℂ) * u)
    (update : (⟨g-(1+β)*x, (1-β)*s⟩ : ℂ) * q = (g : ℂ) * y) :
    joint β g α x * normSq q = g^2 * normSq u := by
  have hy := congrArg normSq copy
  have hq := congrArg normSq update
  rw [normSq_mul, normSq_mul, normSq_ofReal, normSq_apply] at hy hq
  have hc : (α^2 + 2*(1-α)*x) * normSq y = α^2 * normSq u := by
    dsimp only at hy
    linear_combination hy - (1-α)^2 * normSq y * circle
  have ht : den β g x * normSq q = g^2 * normSq y := by
    dsimp only at hq
    unfold den
    linear_combination hq - (1-β)^2 * normSq q * circle
  unfold joint smoothing
  field_simp
  linear_combination (α^2 + 2*(1-α)*x) * ht + g^2 * hc

/-- A nonnegative polynomial on a right neighbourhood has nonnegative
first-order coefficient when its constant term vanishes. -/
private lemma right_slope {p q r : ℝ}
    (h : ∀ x : ℝ, 0 ≤ x → x ≤ 2 → 0 ≤ x * (p + q*x + r*x^2)) : 0 ≤ p := by
  by_contra! hp
  have cn : Continuous (fun x : ℝ => p + q*x + r*x^2) := by fun_prop
  have hc : Tendsto (fun x : ℝ => p + q*x + r*x^2) (𝓝[>] 0) (𝓝 p) := by
    simpa using (cn.continuousWithinAt (x := 0) (s := Set.Ioi 0)).tendsto
  have ht : ∀ᶠ x in 𝓝[>] (0 : ℝ), p + q*x + r*x^2 < 0 :=
    hc.eventually (show ∀ᶠ y in 𝓝 p, y < 0 from gt_mem_nhds hp)
  have hi : ∀ᶠ x in 𝓝[>] (0 : ℝ), x ∈ Set.Ioo (0 : ℝ) 2 := Ioo_mem_nhdsGT (by norm_num)
  obtain ⟨x, hx, hneg⟩ := (hi.and ht).exists
  exact (not_lt_of_ge (h x hx.1.le hx.2.le)) (mul_neg_of_pos_of_neg hx.1 hneg)

/-- Necessary for any copy speed. -/
theorem low_frequency {β g α : ℝ} (h : Safe β g α) :
    0 ≤ 2*((1-β)^2 - (1+β)*g) + smoothing α * g^2 := by
  apply right_slope (q := 4*β + 2*smoothing α*((1-β)^2 - (1+β)*g))
    (r := 4*β*smoothing α)
  intro x hx hx'
  have hh := sub_nonneg.mpr (h x hx hx')
  unfold joint den at hh
  exact hh.trans_eq (by ring)

/-- With no smoothing the low-frequency test is also sufficient. -/
theorem no_copy {β : ℝ} (hb : 0 ≤ β) (g : ℝ) :
    Safe β g 1 ↔ (1+β)*g ≤ (1-β)^2 := by
  constructor
  · intro h
    have he := low_frequency h
    norm_num [smoothing] at he
    linarith
  · intro h x hx _
    simp only [joint, den, smoothing, sub_self, mul_zero, zero_div, zero_mul, add_zero, mul_one]
    have := mul_nonneg (sub_nonneg.mpr h) hx
    nlinarith only [this, mul_nonneg hb (sq_nonneg x)]

/-- The matched mode has this exact peak without the copy. -/
theorem no_copy_peak (β x : ℝ) :
    den β ((1-β)^2) x = ((1-β)^2)^2*(1-β/4) +
      4*β*(x-(1-β)^2/4)^2 := by unfold den; ring

/-- At the matched speed all linear growth at zero frequency cancels. -/
theorem at_match {β : ℝ} (hlt : β < 1) (x : ℝ) :
    joint β ((1-β)^2) (1-β) x - ((1-β)^2)^2 =
      4*β*(1-β)*x^2 + 8*β^2*x^3/(1-β)^2 := by
  have hn : 1-β ≠ 0 := ne_of_gt (sub_pos.mpr hlt)
  unfold joint den smoothing
  field_simp
  ring

private lemma more_copy {a b : ℝ} (ha : 0 < a) (hab : a < b) (hb : b ≤ 1) :
    smoothing b < smoothing a := by
  have h₁ : 2*(1-b) < 2*(1-a) := by linarith
  have h₂ : a^2 ≤ b^2 := by nlinarith
  have h₃ : 0 < b := ha.trans hab
  unfold smoothing
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  exact (mul_lt_mul_of_pos_right h₁ (by positivity : 0 < a^2)).trans_le
    (mul_le_mul_of_nonneg_left h₂ (by linarith))

/-- The recurrence uses g=(1-β)², corresponding to a gradient gain
g/(1-β)=1-β for a normalized first moment. The fastest copy with no
harmonic amplification is then uniquely 1-β. -/
theorem fastest {β α : ℝ} (hb : 0 ≤ β) (hlt : β < 1) (ha : 0 < α) (hu : α ≤ 1) :
    Safe β ((1-β)^2) α ↔ α ≤ 1-β := by
  have hb' := sub_pos.mpr hlt
  constructor
  · intro h
    by_contra! hfast
    have hs := more_copy hb' hfast hu
    have hz : 2*((1-β)^2 - (1+β)*(1-β)^2) + smoothing (1-β) * ((1-β)^2)^2 = 0 := by
      unfold smoothing
      field_simp
      ring
    linarith only [low_frequency h, hz,
      mul_lt_mul_of_pos_right hs (by positivity : 0 < ((1-β)^2)^2)]
  · intro h x hx _
    have hs : smoothing (1-β) ≤ smoothing α := by
      rcases h.eq_or_lt with he | he
      · rw [he]
      · exact (more_copy ha he (by linarith)).le
    have hd : 0 ≤ den β ((1-β)^2) x := by
      rw [no_copy_peak]
      have hf : 0 < 1-β/4 := by linarith
      positivity
    have hsafe : ((1-β)^2)^2 ≤ joint β ((1-β)^2) (1-β) x := by
      rw [← sub_nonneg, at_match hlt]
      positivity
    exact hsafe.trans (mul_le_mul_of_nonneg_left
      (add_le_add le_rfl (mul_le_mul_of_nonneg_right hs hx)) hd)

/-! ## Finite prefixes, including nonzero initial states

Set a = 1-β. Before a tick, q is the parent output, v is its last
increment divided by a, and c is the previous copy of the child's signal.
The input u is the current child signal. The new copy is c' = β c + a u,
the new velocity is v' = β v + a(c' - q), and the new output is q + a v'.
This is the matched recurrence. No sinusoidal input is assumed.
-/

structure State where
  q : ℝ
  v : ℝ
  c : ℝ

def tick (β : ℝ) (w : State) (u : ℝ) : State :=
  let c := β*w.c + (1-β)*u
  let v := β*w.v + (1-β)*(c - w.q)
  ⟨w.q + (1-β)*v, v, c⟩

def storage (β : ℝ) (w : State) : ℝ :=
  (β*((w.q + w.v)^2 + w.c^2) + (w.c - w.q)^2) / (1-β)

def dissipation (β : ℝ) (w : State) (u : ℝ) : ℝ :=
  let c := β*w.c + (1-β)*u
  β*(1-β)*(c - w.q - w.v)^2 + (u - w.c - c + w.q)^2

theorem balance {β : ℝ} (hlt : β < 1) (w : State) (u : ℝ) :
    u^2 - (tick β w u).q^2 =
      dissipation β w u + (storage β (tick β w u) - storage β w) := by
  have hd := sub_pos.mpr hlt
  simp only [tick, dissipation, storage]
  field_simp
  ring

open Finset

theorem finite_balance {β : ℝ} (hlt : β < 1) (w : ℕ → State) (u : ℕ → ℝ)
    (step : ∀ t, w (t+1) = tick β (w t) (u t)) (n : ℕ) :
    (∑ t ∈ range n, (u t)^2) - (∑ t ∈ range n, (w (t+1)).q^2) =
      (∑ t ∈ range n, dissipation β (w t) (u t)) +
      (storage β (w n) - storage β (w 0)) := by
  rw [← sum_sub_distrib, ← sum_range_sub (fun t => storage β (w t)), ← sum_add_distrib]
  exact sum_congr rfl fun t _ => by rw [step]; exact balance hlt _ _

theorem finite_gain {β : ℝ} (hb : 0 ≤ β) (hlt : β < 1)
    (w : ℕ → State) (u : ℕ → ℝ) (step : ∀ t, w (t+1) = tick β (w t) (u t)) (n : ℕ) :
    (∑ t ∈ range n, (w (t+1)).q^2) ≤
      (∑ t ∈ range n, (u t)^2) + storage β (w 0) := by
  have hd := sub_pos.mpr hlt
  have hs : 0 ≤ storage β (w n) := by unfold storage; positivity
  have hg : 0 ≤ ∑ t ∈ range n, dissipation β (w t) (u t) :=
    sum_nonneg fun _ _ => by unfold dissipation; dsimp only; positivity
  linarith only [finite_balance hlt w u step n, hs, hg]

/-- Each higher head reads the output of the one below before the
simultaneous update. An additional boundary term accounts for this tick
of delay. Starting from zero, no depth amplifies prefix energy. -/
theorem chain_gain {β : ℝ} (hb : 0 ≤ β) (hlt : β < 1)
    (w : ℕ → ℕ → State) (u : ℕ → ℕ → ℝ)
    (step : ∀ j t, w j (t+1) = tick β (w j t) (u j t))
    (link : ∀ j t, u (j+1) t = (w j t).q) (depth n : ℕ) :
    (∑ t ∈ range n, (u depth t)^2) ≤ (∑ t ∈ range n, (u 0 t)^2) +
      ∑ j ∈ range depth, (storage β (w j 0) + (w j 0).q^2) := by
  induction depth with
  | zero => simp
  | succ j ih =>
    rw [sum_range_succ (fun i => storage β (w i 0) + (w i 0).q^2)]
    simp_rw [link j]
    have delay := sum_range_sub (fun t => (w j t).q^2) n
    rw [sum_sub_distrib] at delay
    linarith only [ih, delay, finite_gain hb hlt (w j) (u j) (step j) n, sq_nonneg (w j n).q]

/-- Constant smoothing safe for all slower modes, with no assumption
that the fast and slow directions are the same. Gain is per mode. -/
theorem safe_to_match {β g x : ℝ} (hb : 0 ≤ β) (hlt : β < 1)
    (hg : g ≤ (1-β)^2) (hx : 0 ≤ x) :
    g^2 ≤ joint β g (1-β) x := by
  have hp := sub_pos.mpr hlt
  have h₁ : 0 ≤ (1-β)^2 - g := sub_nonneg.mpr hg
  have h₂ : 0 ≤ (1-β)^2 - β*g := by
    nlinarith only [mul_le_mul_of_nonneg_left hg hb, pow_nonneg hp.le 3]
  have h₃ : 0 ≤ 2*(1-β)^2 - (1+β)*g := by linarith
  have factor :
      (joint β g (1-β) x - g^2)*(1-β)^2 =
        2*x*((1-β)^2 - g)*((1-β)^2 - β*g) +
        4*β*x^2*(2*(1-β)^2 - (1+β)*g) + 8*β^2*x^3 := by
    unfold joint den smoothing
    field_simp
    ring
  apply sub_nonneg.mp
  apply nonneg_of_mul_nonneg_left _ (by positivity : 0 < (1-β)^2)
  rw [factor]
  positivity

theorem robust_threshold {β α : ℝ} (hb : 0 ≤ β) (hlt : β < 1)
    (ha : 0 < α) (hu : α ≤ 1) :
    (∀ g : ℝ, 0 < g → g ≤ (1-β)^2 → Safe β g α) ↔ α ≤ 1-β := by
  have hp := sub_pos.mpr hlt
  constructor
  · exact fun h => (fastest hb hlt ha hu).mp (h _ (by positivity) le_rfl)
  intro h g _ hg x hx hx'
  have hs : smoothing (1-β) ≤ smoothing α := by
    rcases h.eq_or_lt with he | he
    · rw [he]
    · exact (more_copy ha he (by linarith)).le
  have hd : 0 ≤ den β g x := by
    have he : den β g x = (g-(1+β)*x)^2 + (1-β)^2*x*(2-x) := by unfold den; ring
    rw [he]
    have hn : 0 ≤ 2-x := by linarith
    positivity
  exact (safe_to_match hb hlt hg hx).trans
    (mul_le_mul_of_nonneg_left (add_le_add le_rfl (mul_le_mul_of_nonneg_right hs hx)) hd)

end
end CopyGain

#print axioms CopyGain.harmonic
#print axioms CopyGain.no_copy
#print axioms CopyGain.no_copy_peak
#print axioms CopyGain.at_match
#print axioms CopyGain.fastest
#print axioms CopyGain.balance
#print axioms CopyGain.finite_balance
#print axioms CopyGain.finite_gain
#print axioms CopyGain.chain_gain
#print axioms CopyGain.robust_threshold
