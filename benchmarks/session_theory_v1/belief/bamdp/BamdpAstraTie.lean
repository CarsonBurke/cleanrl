import Mathlib.Analysis.Real.Sqrt
import Mathlib.Topology.Order.MonotoneConvergence
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Bellman recursion for a hidden tie and a binary reveal

A state s carries a mean m and second moment M for the shared tie. On a
reveal the two likelihoods are (1 ± m)/2. The moment equations below are
unnormalized, so a null branch needs no division. These are hypotheses on
the reveal kernel. The construction of that kernel from a physical landing
is separate.

The signed command a is the physical act times its observed cue sign.
Thus |a| is the departure size and the conditional immediate mean pay is
2 m a − a². With n+1 places left the size is r n, and V n is the value
with n places left.
-/

namespace AstraTieBellman
noncomputable section

structure Tie (S : Type*) where
  m : S → ℝ
  M : S → ℝ
  plus : S → S
  minus : S → S
  variance : ∀ s, m s ^ 2 ≤ M s
  bounded : ∀ s, M s ≤ 1
  pos_mean : ∀ s, (1 + m s) * m (plus s) = m s + M s
  neg_mean : ∀ s, (1 - m s) * m (minus s) = m s - M s
  second : ∀ s, (1 + m s) * M (plus s) + (1 - m s) * M (minus s) = 2 * M s

namespace Tie
variable {S : Type*} (K : Tie S)

def reveal (g : S → ℝ) (s : S) : ℝ :=
  ((1 + K.m s) * g (K.plus s) + (1 - K.m s) * g (K.minus s)) / 2

theorem M_nonneg (s : S) : 0 ≤ K.M s := (sq_nonneg _).trans (K.variance s)

theorem mean_le (s : S) : |K.m s| ≤ Real.sqrt (K.M s) := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (K.variance s)

theorem rms_le_one (s : S) : Real.sqrt (K.M s) ≤ 1 := by
  simpa only [Real.sqrt_one] using Real.sqrt_le_sqrt (K.bounded s)

theorem reveal_mono {g f : S → ℝ} (h : ∀ x, g x ≤ f x) (s : S) :
    K.reveal g s ≤ K.reveal f s := by
  obtain ⟨hlo, hhi⟩ := abs_le.mp ((K.mean_le s).trans (K.rms_le_one s))
  exact div_le_div_of_nonneg_right (add_le_add
    (mul_le_mul_of_nonneg_left (h (K.plus s)) (by linarith only [hlo]))
    (mul_le_mul_of_nonneg_left (h (K.minus s)) (sub_nonneg.mpr hhi))) (by norm_num)

theorem reveal_mean (s : S) : K.reveal K.m s = K.m s := by
  rw [reveal, K.pos_mean, K.neg_mean]
  ring

theorem reveal_second (s : S) : K.reveal K.M s = K.M s := by
  rw [reveal, K.second]
  ring

/-- The gain in squared mean is the expected squared change of mean. -/
theorem reveal_energy (s : S) :
    K.reveal (fun x => K.m x ^ 2) s - K.m s ^ 2 =
      K.reveal (fun x => (K.m x - K.m s) ^ 2) s := by
  have expand : K.reveal (fun x => (K.m x - K.m s) ^ 2) s =
      K.reveal (fun x => K.m x ^ 2) s - 2 * K.m s * K.reveal K.m s + K.m s ^ 2 := by
    unfold reveal
    ring
  rw [expand, K.reveal_mean]
  ring

/-- This cross-multiplied formula also holds at m = ±1. -/
theorem reveal_energy_exact (s : S) :
    (1 - K.m s ^ 2) * (K.reveal (fun x => K.m x ^ 2) s - K.m s ^ 2) =
      (K.M s - K.m s ^ 2) ^ 2 := by
  have hp : (1 + K.m s) * (K.m (K.plus s) - K.m s) = K.M s - K.m s ^ 2 := by
    linarith only [K.pos_mean s]
  have hn : (1 - K.m s) * (K.m (K.minus s) - K.m s) = -(K.M s - K.m s ^ 2) := by
    linarith only [K.neg_mean s]
  rw [K.reveal_energy, reveal]
  calc
    _ = ((1 - K.m s) * ((1 + K.m s) * (K.m (K.plus s) - K.m s)) ^ 2 +
         (1 + K.m s) * ((1 - K.m s) * (K.m (K.minus s) - K.m s)) ^ 2) / 2 := by ring
    _ = _ := by rw [hp, hn]; ring

theorem energy_nonneg (s : S) :
    0 ≤ K.reveal (fun x => K.m x ^ 2) s - K.m s ^ 2 := by
  rw [K.reveal_energy]
  have h := K.reveal_mono (g := fun _ => 0) (fun x => sq_nonneg (K.m x - K.m s)) s
  simpa only [reveal, mul_zero, zero_add, zero_div] using h

/-- One step of the magnitude recursion. Its second input is the expected
squared magnitude at the revealed states. -/
def advance (x y : ℝ) : ℝ := x + (y - x ^ 2) / 2

def r : ℕ → S → ℝ
  | 0, s => |K.m s|
  | n+1, s => advance (r n s) (K.reveal (fun x => r n x ^ 2) s)

def V : ℕ → S → ℝ
  | 0, _ => 0
  | n+1, s => V n s + K.r n s ^ 2

theorem marginal (n : ℕ) (s : S) : K.V (n+1) s - K.V n s = K.r n s ^ 2 := by
  rw [V, add_sub_cancel_left]

theorem first_change (s : S) :
    K.r 1 s - K.r 0 s = (K.reveal (fun x => K.m x ^ 2) s - K.m s ^ 2) / 2 := by
  simp only [r, advance, sq_abs, add_sub_cancel_left]

theorem two_places (s : S) (interior : K.m s ^ 2 < 1) :
    K.r 1 s - K.r 0 s = (K.M s - K.m s ^ 2) ^ 2 / (2 * (1 - K.m s ^ 2)) := by
  rw [K.first_change, eq_div_iff (by positivity : 2 * (1 - K.m s ^ 2) ≠ 0),
    ← K.reveal_energy_exact s]
  ring

theorem invariant (n : ℕ) (s : S) : 0 ≤ K.r n s ∧ K.r n s ≤ Real.sqrt (K.M s) := by
  induction n generalizing s with
  | zero => exact ⟨abs_nonneg _, K.mean_le s⟩
  | succ n ih =>
    obtain ⟨hr, htop⟩ := ih s
    have hone := K.rms_le_one s
    have hlarge := K.reveal_mono (g := fun x => K.r n x ^ 2) (f := K.M)
      (fun x => ((sq_le_sq₀ (ih x).1 (Real.sqrt_nonneg _)).mpr (ih x).2).trans_eq
        (Real.sq_sqrt (K.M_nonneg x))) s
    rw [K.reveal_second] at hlarge
    have hsmall : 0 ≤ K.reveal (fun x => K.r n x ^ 2) s := by
      have h := K.reveal_mono (g := fun _ => 0) (fun x => sq_nonneg (K.r n x)) s
      simpa only [reveal, mul_zero, zero_add, zero_div] using h
    rw [r, advance]
    constructor
    · have hprod := mul_nonneg hr (sub_nonneg.mpr (htop.trans hone))
      linarith only [hr, hprod, hsmall]
    · have hdiff : 0 ≤ 2 - Real.sqrt (K.M s) - K.r n s := by linarith only [htop, hone]
      have hprod := mul_nonneg (sub_nonneg.mpr htop) hdiff
      linarith only [hprod, hlarge, Real.sq_sqrt (K.M_nonneg s)]

theorem size_le_one (n : ℕ) (s : S) : K.r n s ≤ 1 :=
  (K.invariant n s).2.trans (K.rms_le_one s)

private theorem advance_mono {x x' y y' : ℝ} (hx : x ≤ x') (hb : x' ≤ 1)
    (hy : y ≤ y') : advance x y ≤ advance x' y' := by
  have hprod := mul_nonneg (sub_nonneg.mpr hx) (show 0 ≤ 2 - x - x' by linarith)
  unfold advance
  linarith only [hprod, hy]

private theorem advance_strict {x x' y y' : ℝ} (hx : x < x') (hb : x' ≤ 1)
    (hy : y ≤ y') : advance x y < advance x' y' := by
  have hprod := mul_pos (sub_pos.mpr hx) (show 0 < 2 - x - x' by linarith)
  unfold advance
  linarith only [hprod, hy]

theorem size_step (n : ℕ) (s : S) : K.r n s ≤ K.r (n+1) s := by
  induction n generalizing s with
  | zero =>
    apply sub_nonneg.mp
    rw [K.first_change]
    exact div_nonneg (K.energy_nonneg s) (by norm_num)
  | succ n ih =>
    exact advance_mono (ih s) (K.size_le_one (n+1) s)
      (K.reveal_mono (fun x =>
        (sq_le_sq₀ (K.invariant n x).1 (K.invariant (n+1) x).1).mpr (ih x)) s)

theorem size_monotone (s : S) : Monotone (fun n => K.r n s) :=
  monotone_nat_of_le_succ fun n => K.size_step n s

theorem magnitude (n : ℕ) (s : S) : |K.m s| ≤ K.r n s ∧ K.r n s ≤ Real.sqrt (K.M s) :=
  ⟨K.size_monotone s (Nat.zero_le n), (K.invariant n s).2⟩

/-- Strict growth needs uncertainty only at the current state. -/
theorem size_strict (s : S) (uncertain : K.m s ^ 2 < K.M s) (n : ℕ) :
    K.r n s < K.r (n+1) s := by
  induction n with
  | zero =>
    have interior := uncertain.trans_le (K.bounded s)
    apply sub_pos.mp
    rw [K.two_places s interior]
    exact div_pos (sq_pos_of_pos (sub_pos.mpr uncertain)) (by positivity)
  | succ n ih =>
    exact advance_strict ih (K.size_le_one (n+1) s)
      (K.reveal_mono (fun x =>
        (sq_le_sq₀ (K.invariant n x).1 (K.invariant (n+1) x).1).mpr (K.size_step n x)) s)

/-- Twice the optimal magnitude is the linear coefficient in the Bellman
objective after taking the favorable direction. -/
theorem coefficient (n : ℕ) (s : S) :
    K.reveal (K.V n) s = 2 * K.r n s - 2 * |K.m s| + K.V n s := by
  induction n with
  | zero => simp [reveal, V, r]
  | succ n ih =>
    have add : K.reveal (K.V (n+1)) s =
        K.reveal (K.V n) s + K.reveal (fun x => K.r n x ^ 2) s := by
      unfold reveal
      rw [V, V]
      ring
    rw [add, ih, V, r, advance]
    ring

def payoff (n : ℕ) (s : S) (a : ℝ) : ℝ :=
  2 * K.m s * a - a ^ 2 + |a| * K.reveal (K.V n) s + (1 - |a|) * K.V n s

/-- The direction penalty is zero for a correctly signed command or a tie. -/
theorem regret (n : ℕ) (s : S) (a : ℝ) :
    K.V (n+1) s - K.payoff n s a =
      (|a| - K.r n s) ^ 2 + 2 * (|K.m s| * |a| - K.m s * a) := by
  rw [V, payoff, K.coefficient, sub_sq, sq_abs]
  ring

theorem wrong_direction (n : ℕ) (s : S) (a : ℝ) (wrong : K.m s * a ≤ 0) :
    K.V (n+1) s - K.payoff n s a =
      (|a| - K.r n s) ^ 2 + 4 * |K.m s| * |a| := by
  have h : |K.m s| * |a| = -(K.m s * a) := by rw [← abs_mul, abs_of_nonpos wrong]
  rw [K.regret]
  linarith only [h]

theorem payoff_le (n : ℕ) (s : S) (a : ℝ) : K.payoff n s a ≤ K.V (n+1) s := by
  apply sub_nonneg.mp
  rw [K.regret, ← abs_mul]
  exact add_nonneg (sq_nonneg _) (mul_nonneg (by norm_num) (sub_nonneg.mpr (le_abs_self _)))

/-- This equivalence keeps both signs when the posterior mean is zero. -/
theorem optimal_iff (n : ℕ) (s : S) (a : ℝ) :
    K.payoff n s a = K.V (n+1) s ↔ |a| = K.r n s ∧ 0 ≤ K.m s * a := by
  rw [eq_comm, ← sub_eq_zero, K.regret, ← abs_mul]
  have h : 0 ≤ |K.m s * a| - K.m s * a := sub_nonneg.mpr (le_abs_self _)
  rw [add_eq_zero_iff_of_nonneg (sq_nonneg _) (mul_nonneg (by norm_num) h)]
  simp [-abs_mul, sub_eq_zero, abs_eq_self]

/-- Exact maximum over the full signed interval. -/
theorem bellman (n : ℕ) (s : S) :
    IsGreatest (K.payoff n s '' Set.Icc (-1) 1) (K.V (n+1) s) := by
  have hr := (K.invariant n s).1
  have hb := K.size_le_one n s
  constructor
  · rcases le_total 0 (K.m s) with hm | hm
    · exact ⟨K.r n s, abs_le.mp ((abs_of_nonneg hr).le.trans hb),
        (K.optimal_iff n s _).mpr ⟨abs_of_nonneg hr, mul_nonneg hm hr⟩⟩
    · have ha : |-(K.r n s)| = K.r n s := by rw [abs_neg, abs_of_nonneg hr]
      exact ⟨-(K.r n s), abs_le.mp (ha.le.trans hb),
        (K.optimal_iff n s _).mpr ⟨ha, mul_nonneg_of_nonpos_of_nonpos hm (neg_nonpos.mpr hr)⟩⟩
  · rintro _ ⟨a, _, rfl⟩
    exact K.payoff_le n s a

end Tie

section Compression

/-- Expected loss against the told command splits into a charge proportional
to reveal probability and an error in departure size. -/
theorem reveal_loss (α β q : ℝ) :
    α ^ 2 - 2 * q * β + q ^ 2 = 2 * q * (α - β) + (q - α) ^ 2 := by ring

/-- The variance is bounded by the dynamic term and the squared difference
between the chosen magnitude q and the root second moment α. -/
theorem compression_bound {α β p : ℝ} (lo : β ≤ p) (hi : p ≤ α) (q : ℝ) :
    α ^ 2 - β ^ 2 ≤ (α ^ 2 - p ^ 2 + 2 * q * (p - β)) + (q - α) ^ 2 := by
  rcases le_total p q with hp | hp
  · have hprod := mul_nonpos_of_nonneg_of_nonpos (sub_nonneg.mpr lo)
      (show p + β - 2 * q ≤ 0 by linarith only [lo, hp])
    linarith only [hprod, sq_nonneg (q - α)]
  · have hsq : (p - q) ^ 2 ≤ (α - q) ^ 2 :=
      (sq_le_sq₀ (sub_nonneg.mpr hp) (sub_nonneg.mpr (hp.trans hi))).mpr
        (sub_le_sub hi le_rfl)
    linarith only [hsq, sq_nonneg (β - q)]

end Compression

namespace Tie
variable {S : Type*} (K : Tie S)

/-- The second moment minus the expected decrease of Bellman value at
reveal probability q. -/
def D (n : ℕ) (s : S) (q : ℝ) : ℝ :=
  K.M s - K.V (n+1) s + ((1 - q) * K.V n s + q * K.reveal (K.V n) s)

theorem dynamic_term (n : ℕ) (s : S) (q : ℝ) :
    K.D n s q = K.M s - K.r n s ^ 2 + 2 * q * (K.r n s - |K.m s|) := by
  rw [D, V, K.coefficient]
  ring

theorem dynamic_nonneg (n : ℕ) (s : S) {q : ℝ} (hq : 0 ≤ q) : 0 ≤ K.D n s q := by
  rw [K.dynamic_term]
  have hs := (sq_le_sq₀ (K.invariant n s).1 (Real.sqrt_nonneg _)).mpr (K.magnitude n s).2
  rw [Real.sq_sqrt (K.M_nonneg s)] at hs
  exact add_nonneg (sub_nonneg.mpr hs)
    (mul_nonneg (by positivity) (sub_nonneg.mpr (K.magnitude n s).1))

/-- The dynamic term plus exact Bellman regret equals the loss to the told
command, including any wrong-direction penalty. -/
theorem told_decomposition (n : ℕ) (s : S) (a : ℝ) :
    K.D n s |a| + (K.V (n+1) s - K.payoff n s a) = K.M s - 2 * a * K.m s + a ^ 2 := by
  rw [D, payoff]
  ring

theorem state_reveal_loss (s : S) (q : ℝ) :
    K.M s - 2 * q * |K.m s| + q ^ 2 =
      2 * q * (Real.sqrt (K.M s) - |K.m s|) + (q - Real.sqrt (K.M s)) ^ 2 := by
  rw [← reveal_loss, Real.sq_sqrt (K.M_nonneg s)]

theorem state_compression (n : ℕ) (s : S) (q : ℝ) :
    K.M s - K.m s ^ 2 ≤ K.D n s q + (q - Real.sqrt (K.M s)) ^ 2 := by
  have h := compression_bound (K.magnitude n s).1 (K.magnitude n s).2 q
  rw [Real.sq_sqrt (K.M_nonneg s), sq_abs] at h
  rw [K.dynamic_term]
  exact h

end Tie

section Limit
open Filter Topology
namespace Tie
variable {S : Type*} (K : Tie S)

def varianceLeft (s : S) : ℝ := K.M s - K.m s ^ 2

/-- A reveal reduces the expected remaining variance by at least its square. -/
theorem variance_drop (s : S) :
    K.reveal K.varianceLeft s + K.varianceLeft s ^ 2 ≤ K.varianceLeft s := by
  have h : K.reveal K.varianceLeft s = K.reveal K.M s - K.reveal (fun x => K.m x ^ 2) s := by
    unfold reveal varianceLeft
    ring
  rw [h, K.reveal_second, varianceLeft, ← K.reveal_energy_exact s]
  linarith only [mul_nonneg (sq_nonneg (K.m s)) (K.energy_nonneg s)]

theorem reveal_jensen (d : S → ℝ) (s : S) :
    K.reveal d s ^ 2 ≤ K.reveal (fun x => d x ^ 2) s := by
  apply sub_nonneg.mp
  have h : K.reveal (fun x => d x ^ 2) s - K.reveal d s ^ 2 =
      (1 - K.m s ^ 2) * (d (K.plus s) - d (K.minus s)) ^ 2 / 4 := by
    unfold reveal
    ring
  rw [h]
  exact div_nonneg (mul_nonneg (sub_nonneg.mpr ((K.variance s).trans (K.bounded s)))
    (sq_nonneg _)) (by norm_num)

/-- A nonnegative reveal-harmonic function dominated by remaining variance
must vanish. Induction gives n d² ≤ variance for every natural n. -/
theorem harmonic_zero (d : S → ℝ) (hdom : ∀ x, 0 ≤ d x ∧ d x ≤ K.varianceLeft x)
    (harmonic : ∀ x, K.reveal d x = d x) (s : S) : d s = 0 := by
  have budget : ∀ (n : ℕ) (x : S), (n : ℝ) * d x ^ 2 ≤ K.varianceLeft x := by
    intro n
    induction n with
    | zero =>
      intro x
      simp only [Nat.cast_zero, zero_mul]
      exact (hdom x).1.trans (hdom x).2
    | succ n ih =>
      intro x
      have lifted := K.reveal_mono (g := fun y => (n : ℝ) * d y ^ 2)
        (f := K.varianceLeft) ih x
      have scale : K.reveal (fun y => (n : ℝ) * d y ^ 2) x =
          (n : ℝ) * K.reveal (fun y => d y ^ 2) x := by unfold reveal; ring
      rw [scale] at lifted
      have hj := K.reveal_jensen d x
      rw [harmonic] at hj
      have hold := (mul_le_mul_of_nonneg_left hj (Nat.cast_nonneg n)).trans lifted
      have hnew := (sq_le_sq₀ (hdom x).1 ((hdom x).1.trans (hdom x).2)).mpr (hdom x).2
      rw [Nat.cast_succ, add_mul, one_mul]
      exact (add_le_add hold hnew).trans (K.variance_drop x)
  by_contra hne
  obtain ⟨n, hn⟩ := exists_nat_gt (K.varianceLeft s / d s ^ 2)
  exact (budget n s).not_gt ((div_lt_iff₀ (sq_pos_of_ne_zero hne)).mp hn)

private def limitSize (s : S) : ℝ := ⨆ n : ℕ, K.r n s

private theorem r_bounded (s : S) : BddAbove (Set.range (fun n => K.r n s)) := by
  refine ⟨1, ?_⟩
  rintro _ ⟨n, rfl⟩
  exact K.size_le_one n s

private theorem r_converges (s : S) :
    Tendsto (fun n => K.r n s) atTop (𝓝 (K.limitSize s)) :=
  tendsto_atTop_ciSup (K.size_monotone s) (K.r_bounded s)

private theorem limit_square (s : S) :
    K.reveal (fun x => K.limitSize x ^ 2) s = K.limitSize s ^ 2 := by
  have hy : Tendsto (fun n => K.reveal (fun x => K.r n x ^ 2) s) atTop
      (𝓝 (K.reveal (fun x => K.limitSize x ^ 2) s)) :=
    (((K.r_converges (K.plus s)).pow 2 |>.const_mul (1 + K.m s)).add
      ((K.r_converges (K.minus s)).pow 2 |>.const_mul (1 - K.m s))).div_const 2
  have hx := K.r_converges s
  have step : Tendsto (fun n => K.r (n+1) s) atTop
      (𝓝 (advance (K.limitSize s) (K.reveal (fun x => K.limitSize x ^ 2) s))) :=
    hx.add ((hy.sub (hx.pow 2)).div_const 2)
  have heq := tendsto_nhds_unique step (hx.comp (tendsto_add_atTop_nat 1))
  unfold advance at heq
  linarith only [heq]

/-- The limiting size is exactly the root second moment for every such kernel. -/
theorem size_limit (s : S) :
    Tendsto (fun n => K.r n s) atTop (𝓝 (Real.sqrt (K.M s))) := by
  have lo (x : S) : |K.m x| ≤ K.limitSize x := le_ciSup (K.r_bounded x) 0
  have hi (x : S) : K.limitSize x ≤ Real.sqrt (K.M x) :=
    ciSup_le fun n => (K.invariant n x).2
  have hn (x : S) := (abs_nonneg _).trans (lo x)
  have hz : K.M s - K.limitSize s ^ 2 = 0 := by
    apply K.harmonic_zero (fun x => K.M x - K.limitSize x ^ 2) _ _ s
    · intro x
      have h1 := (sq_le_sq₀ (hn x) (Real.sqrt_nonneg _)).mpr (hi x)
      have h2 := (sq_le_sq₀ (abs_nonneg _) (hn x)).mpr (lo x)
      rw [Real.sq_sqrt (K.M_nonneg x)] at h1
      rw [sq_abs] at h2
      exact ⟨sub_nonneg.mpr h1, sub_le_sub le_rfl h2⟩
    · intro x
      calc
        _ = K.reveal K.M x - K.reveal (fun y => K.limitSize y ^ 2) x := by unfold reveal; ring
        _ = _ := by rw [K.reveal_second, K.limit_square]
  rw [sub_eq_zero.mp hz, Real.sqrt_sq (hn s)]
  exact K.r_converges s

end Tie
end Limit

#print axioms Tie.reveal_energy
#print axioms Tie.reveal_energy_exact
#print axioms Tie.two_places
#print axioms Tie.marginal
#print axioms Tie.magnitude
#print axioms Tie.size_monotone
#print axioms Tie.size_strict
#print axioms Tie.regret
#print axioms Tie.wrong_direction
#print axioms Tie.optimal_iff
#print axioms Tie.bellman
#print axioms reveal_loss
#print axioms compression_bound
#print axioms Tie.dynamic_nonneg
#print axioms Tie.told_decomposition
#print axioms Tie.state_reveal_loss
#print axioms Tie.state_compression
#print axioms Tie.variance_drop
#print axioms Tie.harmonic_zero
#print axioms Tie.size_limit

end
end AstraTieBellman
