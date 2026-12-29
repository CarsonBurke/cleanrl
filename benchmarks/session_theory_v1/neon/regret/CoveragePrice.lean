import Mathlib.Tactic

/-!
# One regret bound from the learner's own advantage errors

The finite index set lists all pairs of time and pre-action history.
p is the occupancy under a given course q. The comparator b has
occupancy p·w on the same histories. For a stochastic learner, use
shared observable prefixes and read both courses' memory writes on
them. A comparison with unsupported histories is outside this theorem.

Let d be the length of the supplied difference of command means. The
pointwise premise in 'own_error' follows from downward curvature κ
along those differences, claimed slope norm lag at the issued mean,
and slope error ≤ err/σ. By 'BlurredLevels.slope_budget', err can be
the conditional RMS error of a centered advantage under q. The
performance difference identity gives J_b − J_q = ∑ p·w·gain with
gain the change of q's continuation worth at that history.

This proof needs neither a uniform bound on w nor a global choice of
an action. It is a certificate for a given pair of courses. It makes
no assertion that the coverage cost can be read on a single tape.
-/

open Finset Real
namespace CoveragePrice
noncomputable section

variable {ι : Type*} [Fintype ι]

def energy (p f : ι → ℝ) := ∑ i, p i * (f i)^2

theorem weighted {p : ι → ℝ} (hp : ∀ i, 0 ≤ p i) (f g : ι → ℝ) :
    ∑ i, p i * (f i * g i) ≤ √(energy p f) * √(energy p g) := by
  have h := Real.sum_mul_le_sqrt_mul_sqrt univ (fun i => √(p i) * f i)
    (fun i => √(p i) * g i)
  have sq (a : ι → ℝ) : ∑ i, (√(p i) * a i)^2 = energy p a := by
    simp only [energy, mul_pow, Real.sq_sqrt (hp _)]
  have cross (i : ι) : √(p i) * f i * (√(p i) * g i) = p i * (f i * g i) := by
    rw [mul_mul_mul_comm, Real.mul_self_sqrt (hp i)]
  simpa only [sq, cross] using h

variable (p w d lag err gain : ι → ℝ)

def coverage := energy p (fun i => w i * d i)
def travel := energy (fun i => p i * w i) d
def gap := ∑ i, p i * w i * gain i

theorem own_error {κ σ : ℝ} (hs : 0 < σ)
    (hp : ∀ i, 0 ≤ p i) (hw : ∀ i, 0 ≤ w i)
    (localGain : ∀ i, gain i ≤ d i * (lag i + err i / σ) - κ * (d i)^2 / 2) :
    gap p w gain ≤
      √(coverage p w d) * (√(energy p lag) + √(energy p err) / σ) -
      κ * travel p w d / 2 := by
  let a := fun i => w i * d i
  calc
    _ ≤ ∑ i, p i * w i * (d i * (lag i + err i / σ) - κ * (d i)^2 / 2) :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (localGain i)
        (mul_nonneg (hp i) (hw i))
    _ = (∑ i, p i * (a i * lag i)) + (∑ i, p i * (a i * err i)) / σ -
        κ * travel p w d / 2 := by
      simp only [travel, energy, mul_sum, sum_div, ← sum_add_distrib, ← sum_sub_distrib]
      refine sum_congr rfl fun i _ => ?_
      unfold a
      ring
    _ ≤ √(energy p a) * √(energy p lag) + (√(energy p a) * √(energy p err)) / σ -
        κ * travel p w d / 2 :=
      sub_le_sub (add_le_add (weighted hp a lag)
        (div_le_div_of_nonneg_right (weighted hp a err) hs.le)) le_rfl
    _ = _ := by rw [coverage]; unfold a; ring

theorem price {κ σ : ℝ} (hk : 0 < κ) (hs : 0 < σ)
    (hp : ∀ i, 0 ≤ p i) (hw : ∀ i, 0 ≤ w i)
    (localGain : ∀ i, gain i ≤ d i * (lag i + err i / σ) - κ * (d i)^2 / 2)
    (hn : 0 < travel p w d) :
    gap p w gain ≤ coverage p w d / (2 * κ * travel p w d) *
      (√(energy p lag) + √(energy p err) / σ)^2 := by
  apply (own_error p w d lag err gain hs hp hw localGain).trans
  have hm : 0 ≤ coverage p w d := sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  have h := sq_nonneg (√(coverage p w d) * (√(energy p lag) + √(energy p err) / σ)
    - κ * travel p w d)
  rw [sub_sq, mul_pow, Real.sq_sqrt hm] at h
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
  linarith

/-- No curvature is needed when the two errors vanish at every
history used and the actual change cannot exceed its linearization. -/
theorem no_positive_gap (hp : ∀ i, 0 ≤ p i) (hw : ∀ i, 0 ≤ w i)
    (localGain : ∀ i, p i * w i ≠ 0 → gain i ≤ 0) :
    gap p w gain ≤ 0 := by
  refine sum_nonpos fun i _ => ?_
  by_cases h : p i * w i = 0
  · rw [h, zero_mul]
  exact mul_nonpos_of_nonneg_of_nonpos (mul_nonneg (hp i) (hw i)) (localGain i h)

/-! ## A coverage certificate need not be a common training objective

For payoff −a²/2 and a = m + z with centered unit-variance noise, the
true centered advantage is −m z − (z²−1)/2. Give the forecast coefficient
w to the first term instead of −m. It can be exact. Its claimed slope
with respect to the issued mean is w, and its squared error is (w+m)².

A hypothetical common strictly decreasing function would be monotone
along every interval on which one of the two block updates has a fixed
strict direction. The four sides below are such intervals. This does
not exclude a Lyapunov function for simultaneous updates.
-/

def advantage (w z : ℝ) : ℝ := w * z - (z^2 - 1) / 2

theorem forecast_error (m w z : ℝ) :
    (advantage w z - advantage (-m) z)^2 = (w+m)^2 * z^2 := by
  unfold advantage
  ring

theorem no_common_descent (F : ℝ → ℝ → ℝ) {ε : ℝ} (pos : 0 < ε)
    (actor : ∀ m n w : ℝ, 0 < w * (n - m) → F n w < F m w)
    (critic : ∀ m w v : ℝ, (v + m)^2 < (w + m)^2 → F m v < F m w) :
    False := by
  have sq := sq_pos_of_pos pos
  have right := actor (-2*ε) (2*ε) ε (by nlinarith)
  have down := critic (2*ε) ε (-ε) (by nlinarith)
  have left := actor (2*ε) (-2*ε) (-ε) (by nlinarith)
  have up := critic (-2*ε) (-ε) ε (by nlinarith)
  exact (lt_irrefl _) (up.trans (left.trans (down.trans right)))

end
end CoveragePrice

#print axioms CoveragePrice.weighted
#print axioms CoveragePrice.own_error
#print axioms CoveragePrice.price
#print axioms CoveragePrice.no_positive_gap
#print axioms CoveragePrice.forecast_error
#print axioms CoveragePrice.no_common_descent
