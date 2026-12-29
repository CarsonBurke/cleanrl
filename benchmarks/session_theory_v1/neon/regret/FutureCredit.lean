import MemoryBill

/-!
# What part of an old command can future actions disclose?

At a fixed past, s is one direction of the centred command score and W is
what a reader keeps after the write. The split estimates E[s Y] by E[l m]
where l and m are the means of s and Y given W. The omitted term tests
the residual score r = s - l against Y. All identities concern a given
course. A future event or its conditional law is never an input to acting.

On finite histories, the least squared bound over all public suffix payoffs
of unit second moment is the second moment of E[r | suffix]. It is a sum
over successive disclosures. The initial write precedes this public
suffix. If a later landing is independent of r given the public history
and command, the only new disclosure at that turn is the change of
E[r | public history] at issue.
-/

namespace FutureCredit
noncomputable section
open Finset MemoryBill
variable {Ω X Z : Type*} [Fintype Ω]

def pair (p a b : Ω → ℝ) : ℝ := ∑ i, p i * a i * b i

def sq (p a : Ω → ℝ) : ℝ := ∑ i, p i * (a i)^2

def residual (p s : Ω → ℝ) (w : Ω → X) : Ω → ℝ :=
  fun i => s i - mean p s w i

def omitted (p s y : Ω → ℝ) (w : Ω → X) : ℝ :=
  pair p (residual p s w) y

variable {p : Ω → ℝ} {x : Ω → X} {f : Ω → Z}

theorem project (hp : ∀ i, 0 ≤ p i) (a : Ω → ℝ) {b : Ω → ℝ} (hb : visible x b) :
    pair p a b = pair p (mean p a x) b := by
  have h := orthogonal hp a hb
  simpa only [pair, mul_sub, sub_mul, sum_sub_distrib, sub_eq_zero] using h

theorem swap (p a b : Ω → ℝ) : pair p a b = pair p b a :=
  sum_congr rfl fun _ _ => by ring

theorem split (hp : ∀ i, 0 ≤ p i) (s y : Ω → ℝ) (w : Ω → X) :
    pair p s y - pair p (mean p s w) (mean p y w) = omitted p s y w := by
  rw [swap _ (mean p s w), ← project hp y (visible_mean p s w), swap p y]
  simp only [pair, omitted, residual, mul_sub, sub_mul, sum_sub_distrib]

theorem product (hp : ∀ i, 0 ≤ p i) (s y : Ω → ℝ) (w : Ω → X) :
    omitted p s y w = pair p (residual p s w) (residual p y w) := by
  have h : pair p (residual p s w) (mean p y w) = 0 :=
    orthogonal hp s (visible_mean p y w)
  unfold omitted
  conv_lhs => rw [← sub_zero (pair _ _ _), ← h]
  simp only [pair, residual, mul_sub, sum_sub_distrib]

theorem cauchy (hp : ∀ i, 0 ≤ p i) (a b : Ω → ℝ) :
    pair p a b ^ 2 ≤ sq p a * sq p b := by
  apply Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul
  · exact fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  · exact fun i _ => mul_nonneg (hp i) (sq_nonneg _)
  · exact fun i _ => le_of_eq (by ring)

/-- With y the centred continuation mean, the fraction of fresh noise
retained is at least the squared correlation of s and y. No division
is needed for a constant continuation or an unused command direction. -/
theorem noise_floor (hp : ∀ i, 0 ≤ p i) (s y : Ω → ℝ) (w : Ω → X)
    (h : omitted p s y w = 0) :
    pair p s y ^ 2 ≤ sq p (mean p s w) * sq p y := by
  have he : pair p s y = pair p (mean p s w) y := by
    simpa only [omitted, pair, residual, mul_sub, sub_mul,
      sum_sub_distrib, sub_eq_zero] using h
  rw [he]
  exact cauchy hp _ _

theorem sq_nonnegative (hp : ∀ i, 0 ≤ p i) (a : Ω → ℝ) : 0 ≤ sq p a :=
  sum_nonneg fun i _ => mul_nonneg (hp i) (sq_nonneg _)

theorem self_pair (p a : Ω → ℝ) : pair p a a = sq p a := by
  simp only [pair, sq, pow_two, mul_assoc]

/-- The least constant in the squared test against every actual public
suffix payoff. The mean of the residual given the suffix witnesses equality. -/
theorem least (hp : ∀ i, 0 ≤ p i) (s : Ω → ℝ) (w : Ω → X) (f : Ω → Z) :
    IsLeast {c : ℝ | 0 ≤ c ∧ ∀ y, visible f y →
        omitted p s y w ^ 2 ≤ c * sq p y} (sq p (mean p (residual p s w) f)) := by
  let r := residual p s w
  let a := mean p r f
  have ha : visible f a := visible_mean _ _ _
  refine ⟨⟨sq_nonnegative hp _, fun y hy => ?_⟩, ?_⟩
  · unfold omitted
    rw [project hp _ hy]
    exact cauchy hp _ _
  · intro c hc
    rcases (sq_nonnegative hp a).eq_or_lt with h | h
    · exact h.ge.trans hc.1
    have ht : pair p r a ^ 2 ≤ c * sq p a := hc.2 a ha
    have he : pair p r a = sq p a :=
      (project hp r ha).trans (self_pair p a)
    rw [he, pow_two] at ht
    exact le_of_mul_le_mul_right ht h

/-- All score credit is preserved precisely when the public future
cannot predict the forgotten score, in mean square on supported rows. -/
theorem all_payoffs (hp : ∀ i, 0 ≤ p i) (s : Ω → ℝ) (w : Ω → X) (f : Ω → Z) :
    (∀ y, visible f y → omitted p s y w = 0) ↔
      sq p (mean p (residual p s w) f) = 0 := by
  have hl := least hp s w f
  constructor
  · intro h
    refine le_antisymm (hl.2 ?_) hl.1.1
    exact ⟨le_rfl, fun y hy => by simp [h y hy]⟩
  · intro h y hy
    have hu := hl.1.2 y hy
    rw [h, zero_mul] at hu
    exact sq_eq_zero_iff.mp (le_antisymm hu (sq_nonneg _))

/-- A later record may reveal more than an earlier one. Quantify
exactly how much predictive power this adds. -/
theorem disclosure (hp : ∀ i, 0 ≤ p i) (r : Ω → ℝ)
    (hrefine : ∀ i j, f i = f j → x i = x j) :
    sq p (mean p r f) - sq p (mean p r x) =
      cost p (mean p r f) (mean p r x) := by
  have hx : visible f (mean p r x) :=
    fun i j hij => visible_mean p r x i j (hrefine i j hij)
  have hx0 : visible x (fun _ => 0) := fun _ _ _ => rfl
  have hf0 : visible f (fun _ => 0) := fun _ _ _ => rfl
  have h₁ := projection hp r hx0
  have h₂ := projection hp r hf0
  have h₃ := projection hp r hx
  have zero (v : Ω → ℝ) : cost p v (fun _ => 0) = sq p v := by
    simp only [cost, sq, sub_zero]
  rw [zero, zero] at h₁ h₂
  linarith only [h₁, h₂, h₃]

/-- A public history h grows by one command (record a), then one
landing (record h at the next time). Both may disclose part of r.
If each later landing leaves the conditional mean of r unchanged,
n (t+1) = m t on supported rows and only the command terms and the
initial observation remain. This need not hold at the initial write. -/
theorem path (hp : ∀ i, 0 ≤ p i) (r : Ω → ℝ)
    (h : ℕ → Ω → X) (a : ℕ → Ω → Z) (T : ℕ)
    (past : ∀ t < T, ∀ i j, a t i = a t j → h t i = h t j)
    (issued : ∀ t < T, ∀ i j, h (t+1) i = h (t+1) j → a t i = a t j) :
    let n := fun t => mean p r (h t)
    let m := fun t => mean p r (a t)
    sq p (n T) = sq p (n 0) +
      ∑ t ∈ range T, (cost p (m t) (n t) + cost p (n (t+1)) (m t)) := by
  intro n m
  have step : ∀ t ∈ range T,
      cost p (m t) (n t) + cost p (n (t+1)) (m t) =
        sq p (n (t+1)) - sq p (n t) := by
    intro t ht
    have lt := mem_range.mp ht
    dsimp only [n, m]
    rw [← disclosure hp r (past t lt), ← disclosure hp r (issued t lt)]
    ring
  rw [sum_congr rfl step, sum_range_sub (fun t => sq p (n t)) T]
  ring

/-- With W a summary of R, the score inferred from W must agree with
the score inferred from R for every function of R to get its credit.
Only equality on the support is required. -/
theorem all_means (hp : ∀ i, 0 ≤ p i) (s : Ω → ℝ) (w : Ω → X) (R : Ω → Z)
    (coarse : ∀ i j, R i = R j → w i = w j) :
    (∀ y, visible R y → omitted p s y w = 0) ↔
      cost p (mean p s R) (mean p s w) = 0 := by
  have hw : visible R (mean p s w) :=
    fun i j hij => visible_mean _ _ _ i j (coarse i j hij)
  have test (y : Ω → ℝ) (hy : visible R y) :
      omitted p s y w = pair p (fun i => mean p s R i - mean p s w i) y := by
    have ht : pair p s y = pair p (mean p s R) y := project hp s hy
    unfold pair at ht
    simp only [omitted, pair, residual, mul_sub, sub_mul, sum_sub_distrib, ht]
  let d := fun i => mean p s R i - mean p s w i
  have hd : visible R d := fun i j hij =>
    congrArg₂ (· - ·) (visible_mean _ _ _ i j hij) (hw i j hij)
  change _ ↔ sq p d = 0
  constructor
  · intro h
    exact (self_pair p d).symm.trans ((test d hd).symm.trans (h d hd))
  · intro h y hy
    have hu := cauchy hp d y
    rw [h, zero_mul] at hu
    exact (test y hy).trans (sq_eq_zero_iff.mp (le_antisymm hu (sq_nonneg _)))

/-- The correction uses the real pay y and arbitrary predictions m
and l held before this row. The representation error and the product
of the two fitting errors enter with different signs. -/
theorem corrected (hp : ∀ i, 0 ≤ p i) (s y : Ω → ℝ) (w : Ω → X)
    {m l : Ω → ℝ} (hm : visible w m) (hl : visible w l) :
    pair p s m + pair p l (fun i => y i - m i) - pair p s y =
      pair p (fun i => mean p s w i - l i) (fun i => m i - mean p y w i) -
      omitted p s y w := by
  have h₁ := project hp s hm
  have h₂ : pair p l y = pair p l (mean p y w) := by
    rw [swap p l, project hp y hl, swap]
  have h₃ : pair p l (fun i => y i - m i) = pair p l y - pair p l m := by
    simp only [pair, mul_sub, sum_sub_distrib]
  rw [h₃, h₁, h₂, ← split hp]
  unfold pair
  simp only [mul_sub, sub_mul, sum_sub_distrib]
  ring

end
end FutureCredit

#print axioms FutureCredit.split
#print axioms FutureCredit.product
#print axioms FutureCredit.noise_floor
#print axioms FutureCredit.least
#print axioms FutureCredit.all_payoffs
#print axioms FutureCredit.disclosure
#print axioms FutureCredit.path
#print axioms FutureCredit.all_means
#print axioms FutureCredit.corrected
