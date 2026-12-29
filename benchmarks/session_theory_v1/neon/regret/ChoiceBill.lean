import SelectionNews

/-!
# From selection news to the bill paid by a learner

Fix the comparator f and an auxiliary proof charge w. For any law q,
the first shortfall consists of its own charges, the excess of selection
news over the comparator's mean charge, and a signed difference between
the two laws on expected pay plus charge.

Bounding only the second part suffices for the Bayes value, provided the
charges fit within the expected fall of a nonnegative budget. Its premise
averages over programs that would be best in their respective worlds.
The executed-policy statement is in ExecutedBill. No acting rule uses
either the comparator's frequencies or the proof charges.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
noncomputable section

open SelectionNews

variable {Ω X O : Type*}
    [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    {M : EpisodicBayesModel Ω X O} {R : X → O → ℝ} {f : Ω → X}
    {w : Belief Ω → X → ℝ} {U : Belief Ω → ℝ}

/-- Signed cost left over after charging the comparator's frequencies. -/
def residual (M : EpisodicBayesModel Ω X O) (f : Ω → X) (R : X → O → ℝ)
    (w : Belief Ω → X → ℝ) (b : Belief Ω) : ℝ :=
  (∑ x, news M f R b x) - ∑ x, chance f b x * w b x

/-- Difference against a given executed choice, at the very same belief. -/
def contrast (f : Ω → X) (b : Belief Ω) (y : X) (z : X → ℝ) : ℝ :=
  (∑ x, chance f b x * z x) - z y

def extra (M : EpisodicBayesModel Ω X O) (f : Ω → X) (w : Belief Ω → X → ℝ)
    (b : Belief Ω) (y : X) : ℝ :=
  contrast f b y (fun x => M.meanPay b x + w b x)

/-- A formal price can be drawn from the fall of a fixed potential. -/
def Funded (M : EpisodicBayesModel Ω X O) (U : Belief Ω → ℝ)
    (w : Belief Ω → X → ℝ) : Prop :=
  ∀ b x, w b x ≤ U b - M.after U b x

omit [Fintype X] [Nonempty Ω] [Nonempty X] [DecidableEq Ω] in
theorem chance_nonneg (f : Ω → X) (b : Belief Ω) (x : X) : 0 ≤ chance f b x := by
  apply sum_nonneg
  intro i _
  apply mul_nonneg (b.nonneg i)
  split <;> norm_num

omit [Nonempty Ω] [Nonempty X] [DecidableEq Ω] in
theorem contrast_nonpos (f : Ω → X) (b : Belief Ω) (y : X)
    (z : X → ℝ) (hz : ∀ x, z x ≤ z y) : contrast f b y z ≤ 0 := by
  apply sub_nonpos.mpr
  calc
    _ ≤ ∑ x, chance f b x * z y := sum_le_sum fun x _ =>
      mul_le_mul_of_nonneg_left (hz x) (chance_nonneg f b x)
    _ = _ := by rw [← sum_mul, chance_sum, one_mul]

omit [Nonempty Ω] [Nonempty X] [DecidableEq Ω] in
theorem contrast_add (f : Ω → X) (b : Belief Ω) (y : X) (u v : X → ℝ) :
    contrast f b y (fun x => u x + v x) = contrast f b y u + contrast f b y v := by
  simp only [contrast, mul_add, sum_add_distrib]
  ring

omit [Nonempty Ω] [Nonempty X] [DecidableEq Ω] in
theorem contrast_level (f : Ω → X) (b : Belief Ω) (y : X) (u : X → ℝ) (c : ℝ) :
    contrast f b y (fun x => u x + c) = contrast f b y u := by
  simp only [contrast, mul_add, sum_add_distrib, ← sum_mul, chance_sum, one_mul]
  ring

theorem residual_eq (hr : Reveals M R) (hf : Told M f) (w : Belief Ω → X → ℝ)
    (b : Belief Ω) :
    residual M f R w b =
      M.bestWorldPay b - ∑ x, chance f b x * (M.meanPay b x + w b x) := by
  rw [residual, ← selection_eq f b hr hf]
  simp only [mul_add, sum_add_distrib]
  ring

/-- Item 19 for any mixture q. The equality itself only needs linearity. -/
theorem split_law (hr : Reveals M R) (hf : Told M f) (w : Belief Ω → X → ℝ)
    (b : Belief Ω) (q : X → ℝ) :
    M.bestWorldPay b - ∑ x, q x * M.meanPay b x =
      (∑ x, q x * w b x) + residual M f R w b +
        ∑ x, (chance f b x - q x) * (M.meanPay b x + w b x) := by
  rw [residual_eq hr hf]
  simp only [sub_mul, mul_add, sum_sub_distrib, sum_add_distrib]
  ring

theorem split_choice (hr : Reveals M R) (hf : Told M f) (w : Belief Ω → X → ℝ)
    (b : Belief Ω) (y : X) :
    M.bestWorldPay b - M.meanPay b y =
      w b y + residual M f R w b + extra M f w b y := by
  rw [residual_eq hr hf, extra, contrast]
  ring

/-- Against the known-best comparator, only the choice it would actually
    make in each world is needed. -/
theorem residual_by_world (hr : Reveals M R) (hf : Told M f) (w : Belief Ω → X → ℝ)
    (b : Belief Ω) :
    residual M f R w b =
      ∑ ω, b.p ω * (M.pay ω (f ω) - M.meanPay b (f ω) - w b (f ω)) := by
  rw [residual_eq hr hf]
  unfold bestWorldPay chance
  simp_rw [sum_mul]
  rw [sum_comm (s := (univ : Finset X)), ← sum_sub_distrib]
  refine sum_congr rfl fun ω _ => ?_
  simp [← hf ω, mul_ite, ite_mul]
  ring

/-- It suffices to cover the average over told choices at each belief.
    We only take a weighted sum of inequalities for the Bayes value. -/
theorem regret_le_average (hr : Reveals M R) (hf : Told M f)
    (hU : ∀ b, 0 ≤ U b) (hw : Funded M U w) {ε : ℝ}
    (he : ∀ b, residual M f R w b ≤ ε) :
    ∀ (L : ℕ) (b : Belief Ω), M.bayesRegret L b ≤ U b + L * ε
  | 0, b => by simpa [bayesRegret_zero] using hU b
  | L+1, b => by
    have h (x : X) : M.bayesRegret (L+1) b + (M.meanPay b x + w b x) ≤
        M.bestWorldPay b + U b + L * ε := by
      have hr' : (∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) ≤
          M.after U b x + L * ε := by
        calc
          _ ≤ ∑ o, M.obsProb b x o * (U (M.post b x o) + L * ε) := by
            refine sum_le_sum fun o _ => mul_le_mul_of_nonneg_left ?_ (M.obsProb_nonneg b x o)
            exact regret_le_average hr hf hU hw he L _
          _ = _ := by
            simp only [mul_add, sum_add_distrib, ← sum_mul, M.obsProb_sum_one, one_mul, after]
      linarith only [M.regret_step L b x, hr', hw b x]
    have ha := sum_le_sum (s := univ) fun x _ =>
      mul_le_mul_of_nonneg_left (h x) (chance_nonneg f b x)
    rw [← sum_mul, chance_sum, one_mul] at ha
    simp only [mul_add, sum_add_distrib, ← sum_mul, chance_sum, one_mul] at ha
    have hh := he b
    rw [residual_eq hr hf] at hh
    simp only [mul_add, sum_add_distrib] at hh
    rw [Nat.cast_add, Nat.cast_one]
    linarith

#print axioms split_law
#print axioms residual_by_world
#print axioms regret_le_average

end
end SelfBootstrapRegret.EpisodicBayesModel.ChoiceBill
