import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Analysis.Convex.Integral
import Mathlib.Tactic

/-!
# One bit for a distribution or one bit for a lasting effect

Item 272. A rare fact has probability 1/10 and an independent fact
has probability 1/2. The encoder writes one bit before learning which
signs will load the two effects. Any unequal split of the four atoms
has probability at most 9/20 on its smaller side.

Information is in nats. The improvement in honest log score is mutual
information, written as entropy of the retained bit less conditional
entropy given the pay observation and the supplied signs. The only
accuracy assumption is a decoder for the fair fact with mean error at
most 1/100000. No Gaussian tail estimate is assumed proved here.

Squared loss concerns the two lasting effects. The final section
compares it with a scalar sum under independent fair signs.
-/

namespace PayBit
open Real MeasureTheory
noncomputable section

abbrev Bit := Bool → Bool → Bool

def bit (z : Bool) : ℝ := if z then 1 else 0

def mean (f : Bool → Bool → ℝ) : ℝ :=
  (9 * (f false false + f false true) + f true false + f true true) / 20

def mass (w : Bit) : ℝ := mean fun x y => bit (w x y)

def rare : Bit := fun x _ => x

def fair : Bit := fun _ y => y

/-- The two conditional chances of writing true coincide. -/
def IndependentRare (w : Bit) : Prop :=
  bit (w false false) + bit (w false true) = bit (w true false) + bit (w true true)

theorem fair_mass : mass fair = 2⁻¹ := by norm_num [mass, mean, fair, bit]

theorem split (w : Bit) :
    (mass w = 2⁻¹ ∧ IndependentRare w) ∨
    (0 ≤ mass w ∧ mass w ≤ 9 / 20) ∨ (11 / 20 ≤ mass w ∧ mass w ≤ 1) := by
  simp only [mass, IndependentRare, mean]
  cases w false false <;> cases w false true <;>
    cases w true false <;> cases w true true <;> norm_num [bit]

theorem balanced_independent {w : Bit} (h : mass w = 2⁻¹) : IndependentRare w := by
  rcases split w with h' | h' | h'
  · exact h'.2
  · linarith [h'.2]
  · linarith [h'.1]

theorem fair_entropy : binEntropy (mass fair) = log 2 := by
  rw [fair_mass, binEntropy_two_inv]

theorem unbalanced_entropy {w : Bit} (h : mass w ≠ 2⁻¹) :
    binEntropy (mass w) ≤ binEntropy (9 / 20) := by
  rcases split w with h' | h' | h'
  · exact (h h'.1).elim
  · exact binEntropy_strictMonoOn.monotoneOn ⟨h'.1, by linarith [h'.2]⟩
      (by norm_num [Set.mem_Icc]) h'.2
  · rw [← binEntropy_one_sub (mass w)]
    exact binEntropy_strictMonoOn.monotoneOn ⟨by linarith [h'.2], by linarith [h'.1]⟩
      (by norm_num [Set.mem_Icc]) (by linarith [h'.1])

/-- A rational separation from the best entropy. Splitting each logarithm
in two improves the elementary tangent bound enough for this comparison. -/
theorem entropy_gap : binEntropy (9 / 20) + 1 / 500 < log 2 := by
  have splitLog (x y : ℝ) (hx : 0 < x) (hy : 0 < y) :
      1 - x⁻¹ + (1 - y⁻¹) ≤ log (x * y) := by
    rw [log_mul hx.ne' hy.ne']
    exact add_le_add (one_sub_inv_le_log_of_pos hx) (one_sub_inv_le_log_of_pos hy)
  have a := splitLog (19/20) (18/19) (by norm_num) (by norm_num)
  have b := splitLog (21/20) (22/21) (by norm_num) (by norm_num)
  rw [show (19:ℝ)/20 * (18/19) = 2 * (9/20) by norm_num,
      log_mul (by norm_num) (by norm_num)] at a
  rw [show (21:ℝ)/20 * (22/21) = 2 * (1 - 9/20) by norm_num,
      log_mul (by norm_num) (by norm_num)] at b
  simp only [binEntropy, log_inv]
  linarith

theorem small_entropy {p : ℝ} (hp : 0 ≤ p) (hq : p ≤ 1 / 100000) :
    binEntropy p < 1 / 500 := by
  refine (binEntropy_strictMonoOn.monotoneOn ⟨hp, by linarith⟩
    (show (1 / 100000 : ℝ) ∈ Set.Icc 0 (2⁻¹) by norm_num) hq).trans_lt ?_
  have h := log_le_sub_one_of_pos (show (0 : ℝ) < 10 by norm_num)
  have h' := log_le_sub_one_of_pos
    (show 0 < (1 - 1 / 100000 : ℝ)⁻¹ by norm_num)
  rw [binEntropy, show (1 / 100000 : ℝ)⁻¹ = 10 ^ 5 by norm_num, log_pow]
  linarith

section Information
variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- For any deterministic decoder of a bit, the posterior chance of
a mistake equals either the posterior chance of true or its complement.
Both have the same entropy. -/
theorem decoder_entropy (posterior : ℝ) (guess : Bool) :
    binEntropy (if guess then 1 - posterior else posterior) = binEntropy posterior := by
  cases guess <;> simp

/-- `err` is the decoder's conditional chance of error. -/
def saving (μ : Measure Ω) (w : Bit) (err : Ω → ℝ) : ℝ :=
  binEntropy (mass w) - ∫ x, binEntropy (err x) ∂μ

theorem log_winner_balanced {w : Bit} {err other : Ω → ℝ}
    (hd : ∀ᵐ x ∂μ, err x ∈ Set.Icc (0 : ℝ) 1)
    (hi : Integrable err μ) (hh : Integrable (binEntropy ∘ err) μ)
    (he : (∫ x, err x ∂μ) ≤ 1 / 100000)
    (ho : ∀ᵐ x ∂μ, other x ∈ Set.Icc (0 : ℝ) 1)
    (hw : saving μ fair err ≤ saving μ w other) :
    mass w = 2⁻¹ := by
  have hJ := strictConcave_binEntropy.concaveOn.le_map_integral
    binEntropy_continuous.continuousOn isClosed_Icc hd hi hh
  have hs := small_entropy (integral_nonneg_of_ae (hd.mono fun _ h => h.1)) he
  have hn : 0 ≤ ∫ x, binEntropy (other x) ∂μ :=
    integral_nonneg_of_ae (ho.mono fun _ h => binEntropy_nonneg h.1 h.2)
  by_contra h
  unfold saving at hw
  rw [fair_entropy] at hw
  linarith only [hJ, hs, hn, hw, unbalanced_entropy h, entropy_gap]

end Information

/-- Squared prediction loss for the two paid directions. Common offsets
known even without the bit have been subtracted. -/
def square (w : Bit) (t u : ℝ) (a b : Bool → ℝ) : ℝ :=
  mean fun x y => (t * bit x - a (w x y)) ^ 2 + (u * bit y - b (w x y)) ^ 2

theorem square_rare (t u : ℝ) :
    square rare t u (fun w => t * bit w) (fun _ => u / 2) = u ^ 2 / 4 := by
  simp [square, mean, rare, bit]
  ring

private theorem same_mean {w : Bit} (hi : IndependentRare w) (a : Bool → ℝ) :
    a (w false false) + a (w false true) = a (w true false) + a (w true true) := by
  have h (z : Bool) : a z = a false + (a true - a false) * bit z := by
    cases z <;> simp [bit]
  rw [h (w false false), h (w false true), h (w true false), h (w true true)]
  unfold IndependentRare at hi
  linear_combination (a true - a false) * hi

/-- Any bit independent of the rare fact loses at least t² Var(Z₁).
The two readers can be arbitrary, including biased readers. -/
theorem square_floor {w : Bit} (hi : IndependentRare w) (t u : ℝ) (a b : Bool → ℝ) :
    9 * t ^ 2 / 100 ≤ square w t u a b := by
  have he : square w t u a b = 9 * t ^ 2 / 100 +
      mean (fun x y => (t / 10 - a (w x y)) ^ 2 + (u * bit y - b (w x y)) ^ 2) := by
    simp only [square, mean, show bit false = 0 by rfl, show bit true = 1 by rfl]
    linear_combination (9 * t / 100) * same_mean hi a
  rw [he]
  exact le_add_of_nonneg_right (by unfold mean; positivity)

theorem gap_at_four {w : Bit} (hw : mass w = 2⁻¹) (a b : Bool → ℝ) :
    144 / 100 ≤ square w 4 1 a b ∧
      square rare 4 1 (fun x => 4 * bit x) (fun _ => 1 / 2) = 1 / 4 := by
  constructor
  · convert square_floor (balanced_independent hw) 4 1 a b using 1
    norm_num
  · simpa using square_rare 4 1

/-- A completely unrestricted forecast of the scalar total, indexed
by the retained bit and by the two independent fair signs. -/
structure Forecast where
  pp : Bool → ℝ
  pn : Bool → ℝ
  np : Bool → ℝ
  nn : Bool → ℝ

def signedLoss (f : Forecast) (z : Bool) (x y : ℝ) : ℝ :=
  ((x + y - f.pp z) ^ 2 + (x - y - f.pn z) ^ 2 +
   (-x + y - f.np z) ^ 2 + (-x - y - f.nn z) ^ 2) / 4

def total (w : Bit) (t u : ℝ) (f : Forecast) : ℝ :=
  mean fun x y => signedLoss f (w x y) (t * bit x) (u * bit y)

def Forecast.first (f : Forecast) (z : Bool) : ℝ :=
  (f.pp z + f.pn z - f.np z - f.nn z) / 4

def Forecast.second (f : Forecast) (z : Bool) : ℝ :=
  (f.pp z - f.pn z + f.np z - f.nn z) / 4

private theorem project (f : Forecast) (z : Bool) (x y : ℝ) :
    (x - f.first z) ^ 2 + (y - f.second z) ^ 2 ≤ signedLoss f z x y := by
  unfold Forecast.first Forecast.second signedLoss
  nlinarith [sq_nonneg (f.pp z + f.nn z), sq_nonneg (f.pn z + f.np z)]

theorem total_floor {w : Bit} (hi : IndependentRare w) (t u : ℝ) (f : Forecast) :
    9 * t ^ 2 / 100 ≤ total w t u f := by
  refine (square_floor hi t u f.first f.second).trans ?_
  unfold square total mean
  gcongr <;> apply project

def linear (a b : Bool → ℝ) : Forecast where
  pp := fun z => a z + b z
  pn := fun z => a z - b z
  np := fun z => -a z + b z
  nn := fun z => -a z - b z

theorem total_rare (t u : ℝ) :
    total rare t u (linear (fun z => t * bit z) (fun _ => u / 2)) = u ^ 2 / 4 := by
  have h (a b : Bool → ℝ) (z : Bool) (x y : ℝ) :
      signedLoss (linear a b) z x y = (x - a z) ^ 2 + (y - b z) ^ 2 := by
    unfold signedLoss linear
    ring
  simp only [total, h]
  exact square_rare t u

end
end PayBit

#print axioms PayBit.unbalanced_entropy
#print axioms PayBit.log_winner_balanced
#print axioms PayBit.square_floor
#print axioms PayBit.gap_at_four
#print axioms PayBit.total_floor
#print axioms PayBit.total_rare
