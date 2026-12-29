import CreditSharing

/-!
# The covariance that survives honest one-step forecasts

Fix a deterministic tie breaking for the best episode program in each
world. For every supplied program x, consider both the chance that x is
best and the forecast of its total pay. Their changes can each have zero
mean and still have a positive product.

The resulting sum of covariances is the advantage from knowing which
program is best, compared with assigning programs their marginal weights
independently of the world. An arbitrary learner incurs a further signed
difference of mean pays. No comparison uses the posterior probability of
an event conditional on having freely selected a program in the real life.
All laws here intervene with the same supplied x in every world.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.SelectionNews
noncomputable section

variable {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    {M : EpisodicBayesModel Ω X O}

/-- An observed total with the given conditional means. -/
def Reveals (M : EpisodicBayesModel Ω X O) (R : X → O → ℝ) : Prop :=
  ∀ ω x, (∑ o, M.lik ω x o * R x o) = M.pay ω x

/-- The comparator is given. Its choice in each possible world attains
    the told best episode pay there. Ties may be resolved arbitrarily. -/
def Told (M : EpisodicBayesModel Ω X O) (f : Ω → X) : Prop :=
  ∀ ω, M.pay ω (f ω) = univ.sup' univ_nonempty (fun x => M.pay ω x)

def chance (f : Ω → X) (b : Belief Ω) (x : X) : ℝ :=
  ∑ ω, b.p ω * (if f ω = x then 1 else 0)

variable (f : Ω → X) (b : Belief Ω) (x : X) {R : X → O → ℝ}

omit [Nonempty Ω] [Nonempty X] [DecidableEq Ω] in
theorem chance_sum : ∑ x, chance f b x = 1 := by
  simp only [chance]
  rw [sum_comm]
  simpa using b.sum_one

theorem chance_step (M : EpisodicBayesModel Ω X O) (o : O) :
    M.obsProb b x o * chance f (M.post b x o) x =
    ∑ ω, b.p ω * M.lik ω x o * (if f ω = x then 1 else 0) := by
  rw [chance, mul_sum]
  refine sum_congr rfl fun ω _ => ?_
  rw [← mul_assoc]
  congr 1
  by_cases h : M.obsProb b x o = 0
  · have hz := (sum_eq_zero_iff_of_nonneg
      (fun ω (_ : ω ∈ univ) => mul_nonneg (b.nonneg ω) (M.lik_nonneg ω x o))).mp h
    rw [h, zero_mul, hz ω (mem_univ _)]
  · simp only [post, h, ↓reduceDIte]
    exact mul_div_cancel₀ _ h

theorem chance_martingale (M : EpisodicBayesModel Ω X O) :
    ∑ o, M.obsProb b x o * chance f (M.post b x o) x = chance f b x := by
  simp_rw [chance_step]
  rw [sum_comm]
  unfold chance
  refine sum_congr rfl fun ω _ => ?_
  rw [← sum_mul, ← mul_sum, M.lik_sum, mul_one]

omit [Nonempty Ω] [Nonempty X] [Nonempty O] [DecidableEq Ω] [DecidableEq X] [DecidableEq O] in
theorem observed_mean (hr : Reveals M R) :
    ∑ o, M.obsProb b x o * R x o = M.meanPay b x := by
  simp only [obsProb, sum_mul, mul_assoc]
  rw [sum_comm]
  unfold meanPay
  refine sum_congr rfl fun ω _ => ?_
  rw [← mul_sum, hr ω x]

theorem joint_read (hr : Reveals M R) :
    ∑ o, M.obsProb b x o * chance f (M.post b x o) x * R x o =
    ∑ ω, b.p ω * (if f ω = x then 1 else 0) * M.pay ω x := by
  simp_rw [chance_step, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun ω _ => ?_
  rw [← hr ω x, mul_sum]
  exact sum_congr rfl fun o _ => by ring

/-- Each factor is centered under the actual predictive distribution for x. -/
def news (M : EpisodicBayesModel Ω X O) (f : Ω → X) (R : X → O → ℝ)
    (b : Belief Ω) (x : X) : ℝ :=
  ∑ o, M.obsProb b x o * (chance f (M.post b x o) x - chance f b x) *
    (R x o - M.meanPay b x)

theorem news_eq (hr : Reveals M R) :
    news M f R b x = (∑ ω, b.p ω * (if f ω = x then 1 else 0) * M.pay ω x)
      - chance f b x * M.meanPay b x := by
  let p := chance f b x
  let J := M.meanPay b x
  have hterm (o : O) :
      M.obsProb b x o * (chance f (M.post b x o) x - p) * (R x o - J) =
      M.obsProb b x o * chance f (M.post b x o) x * R x o
        - p * (M.obsProb b x o * R x o)
        - M.obsProb b x o * chance f (M.post b x o) x * J
        + M.obsProb b x o * (p * J) := by ring
  change (∑ o, M.obsProb b x o * (chance f (M.post b x o) x - p) * (R x o - J)) = _
  simp_rw [hterm, sum_add_distrib, sum_sub_distrib]
  rw [joint_read f b x hr, ← mul_sum, observed_mean b x hr, ← sum_mul,
    chance_martingale, ← sum_mul, M.obsProb_sum_one]
  unfold p J
  ring

/-- Regret in one episode, at any actual distribution q over programs.
    The second term is signed. In particular it can be negative. -/
theorem shortfall_eq (hr : Reveals M R) (hf : Told M f) (q : X → ℝ) :
    M.bestWorldPay b - ∑ x, q x * M.meanPay b x =
      (∑ x, news M f R b x) + ∑ x, (chance f b x - q x) * M.meanPay b x := by
  have h : (∑ x, ∑ ω, b.p ω * (if f ω = x then 1 else 0) * M.pay ω x)
      = M.bestWorldPay b := by
    rw [sum_comm]
    unfold bestWorldPay
    refine sum_congr rfl fun ω _ => ?_
    simp [← hf ω, mul_ite, ite_mul]
  simp_rw [fun x => news_eq f b x hr, sub_mul, sum_sub_distrib]
  rw [h]
  ring

/-- The part left after using the comparator's marginal frequencies.
    This is a value identity and uses no acting rule. -/
theorem selection_eq (hr : Reveals M R) (hf : Told M f) :
    M.bestWorldPay b - ∑ x, chance f b x * M.meanPay b x = ∑ x, news M f R b x := by
  simpa using shortfall_eq f b hr hf (chance f b)

section Prefix

variable {I : Type*} [Fintype I]

/-- Two martingales give these orthogonalities along the prefixes of one
    supplied program. Only these mixed moments are needed. -/
structure Centered (w : I → ℝ) (p v : ℕ → I → ℝ) (p₀ v₀ : ℝ) (H : ℕ) : Prop where
  start : ∀ i, p 0 i = p₀
  price : ∀ t < H, (∑ i, w i * (p t i - p₀) * (v (t+1) i - v t i)) = 0
  prob : ∀ t < H, (∑ i, w i * (v t i - v₀) * (p (t+1) i - p t i)) = 0

/-- Covariance of terminal changes is the sum of products of simultaneous
    innovations. No independence between the two processes is assumed. -/
theorem innovations {w : I → ℝ} {p v : ℕ → I → ℝ} {p₀ v₀ : ℝ} {H : ℕ}
    (hc : Centered w p v p₀ v₀ H) :
    (∑ i, w i * (p H i - p₀) * (v H i - v₀)) =
    ∑ t ∈ range H, ∑ i, w i * (p (t+1) i - p t i) * (v (t+1) i - v t i) := by
  let z (t : ℕ) := ∑ i, w i * (p t i - p₀) * (v t i - v₀)
  have h0 : z 0 = 0 := by simp [z, hc.start]
  have hstep (t : ℕ) (ht : t < H) :
      z (t+1) - z t =
      ∑ i, w i * (p (t+1) i - p t i) * (v (t+1) i - v t i) := by
    rw [← add_zero (∑ i, _ * (p (t+1) i - p t i) * _), ← hc.price t ht]
    rw [← add_zero ((∑ i, _ * (p (t+1) i - p t i) * _) + _), ← hc.prob t ht]
    unfold z
    rw [← sum_sub_distrib, ← sum_add_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have htotal := sum_range_sub z H
  rw [h0, sub_zero] at htotal
  exact htotal.symm.trans (sum_congr rfl fun t ht => hstep t (mem_range.mp ht))

end Prefix

/-- Read a given program at each turn instead of only at the end. -/
theorem news_by_turn (M : EpisodicBayesModel Ω X O) (R : X → O → ℝ)
    (H : ℕ) (p v : ℕ → O → ℝ)
    (hc : Centered (M.obsProb b x) p v (chance f b x) (M.meanPay b x) H)
    (hp : ∀ o, p H o = chance f (M.post b x o) x) (hv : ∀ o, v H o = R x o) :
    news M f R b x =
      ∑ t ∈ range H, ∑ o, M.obsProb b x o * (p (t+1) o - p t o) *
        (v (t+1) o - v t o) := by
  simpa only [news, hp, hv] using innovations hc

#print axioms shortfall_eq
#print axioms selection_eq
#print axioms news_by_turn

end
end SelfBootstrapRegret.EpisodicBayesModel.SelectionNews
