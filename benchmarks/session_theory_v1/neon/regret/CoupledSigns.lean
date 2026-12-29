import ComponentCredit

/-!
# A fixed pairing can hide all aggregate evidence

There are `m` unknown signs and `2m` command coordinates. The two hidden
signs in each pair are opposite. The supplied commands may depend on the
entire preceding tape, subject only to agreement within each fixed pair
during data collection. This restriction does not apply to the terminal
decision or the informed comparator.

Every collection command has zero mean pay. Only a visible credit tag can
distinguish the paired worlds, and flipping one hidden sign affects just two
tags. This is a lower bound for these supplied designs. A design that varies
the two coordinates separately need not have this obstruction.
-/

open Finset
namespace TapeLimits.Component

noncomputable section

variable {I X : Type} [Fintype I] [Nonempty I]

/-- The two members of pair i have signs xᵢ and −xᵢ. -/
def pairWorld (x : I → Bool) (p : I × Bool) : Bool :=
  if p.2 then x p.1 else !(x p.1)

def paired (a : I × Bool → Bool) : Prop := ∀ i, a (i, true) = a (i, false)

omit [Fintype I] [Nonempty I] in
@[simp] lemma pair_true (x : I → Bool) (i : I) :
    sign (pairWorld x (i, true)) = sign (x i) := rfl

omit [Fintype I] [Nonempty I] in
@[simp] lemma pair_false (x : I → Bool) (i : I) :
    sign (pairWorld x (i, false)) = -sign (x i) := by
  cases h : x i <;> norm_num [pairWorld, h, sign]

omit [Nonempty I] in
lemma pair_dimension (I : Type) [Fintype I] : d (I × Bool) = d I * 2 := by
  simp [d, Fintype.card_prod]

/-- Reduction of arbitrary terminal coordinate means to one mean per pair. -/
def pairMean (f : I × Bool → X → ℝ) (i : I) (z : X) :=
  (f (i, true) z - f (i, false) z) / 2

omit [Fintype I] [Nonempty I] in
lemma pairMean_bound (f : I × Bool → X → ℝ) (hf : ∀ p z, |f p z| ≤ 1) (i : I) (z : X) :
    |pairMean f i z| ≤ 1 := by
  have ht := abs_le.mp (hf (i, true) z)
  have hf' := abs_le.mp (hf (i, false) z)
  unfold pairMean
  exact abs_le.mpr ⟨by linarith, by linarith⟩

omit [Nonempty I] in
theorem pair_alignment [Fintype X] (P : Law X) (x : I → Bool) (f : I × Bool → X → ℝ) :
    ∑ p, sign (pairWorld x p) * P.avg (f p) =
      2 * ∑ i, sign (x i) * P.avg (pairMean f i) := by
  rw [Fintype.sum_prod_type, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_bool, pair_true, pair_false]
  simp only [Law.avg, pairMean, ← mul_div_assoc, mul_sub, ← sum_div, sum_sub_distrib]
  ring

namespace Channel
variable (C : Channel)

theorem paired_total (a : I × Bool → Bool) (ha : paired a) (x : I → Bool) :
    C.total a (pairWorld x) = 0 := by
  rw [C.total_eq, Fintype.sum_prod_type]
  have hz (i : I) : ∑ b : Bool, sign (a (i,b)) * sign (pairWorld x (i,b)) = 0 := by
    rw [Fintype.sum_bool, pair_true, pair_false, ha i]
    ring
  simp only [hz, sum_const_zero, mul_zero]

theorem paired_cond (a : I × Bool → Bool) (ha : paired a) (x : I → Bool) (p : I × Bool) :
    C.cond a (pairWorld x) p = C.α * C.u * agree a (pairWorld x) p := by
  rw [cond, C.paired_total a ha x]
  ring

abbrev PairCommands (I : Type) := Commands (I × Bool) ((I × Bool) × Bool)

/-- The ordinary tagged experiment restricted to paired hidden worlds. -/
def pairRows (a : PairCommands I) : Experiment (I → Bool) ((I × Bool) × Bool) :=
  fun i z x => C.joint (a i z) (pairWorld x)

theorem pair_run (a : PairCommands I) (x : I → Bool) (k : ℕ) :
    (C.pairRows a).run x k = (C.taggedRows a).run (pairWorld x) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Experiment.run, Experiment.run, ih]
    rfl

private lemma coin_eq {m n : ℝ} (hm : |m| ≤ 1/2) (hn : |n| ≤ 1/2) (e : m = n) :
    coin m hm = coin n hn := by subst n; rfl

/-- With zero tag credit, the entire observed tape has exactly the same
law in every paired world, even under adaptive collection commands. -/
theorem zero_credit_tapes (a : PairCommands I) (ha : ∀ i z, paired (a i z))
    (hα : C.α = 0) (x y : I → Bool) (k : ℕ) :
    (C.taggedRows a).run (pairWorld x) k = (C.taggedRows a).run (pairWorld y) k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    rw [Experiment.run, Experiment.run, ih]
    congr 1
    funext z
    unfold taggedRows joint
    congr 1
    funext p
    apply coin_eq
    rw [C.paired_cond _ (ha k z), C.paired_cond _ (ha k z), hα, zero_mul, zero_mul, zero_mul]

variable [DecidableEq I]

/-- Under zero tag credit, the alignment averaged over all paired worlds
is exactly zero for every decoder, at every tape length. -/
theorem zero_credit_mean (a : PairCommands I) (ha : ∀ i z, paired (a i z))
    (hα : C.α = 0) (k : ℕ) (f : I × Bool → Tape ((I × Bool) × Bool) k → ℝ) :
    ∑ x : I → Bool, ∑ p, sign (pairWorld x p) *
      ((C.taggedRows a).run (pairWorld x) k).avg (f p) = 0 := by
  let g := fun (i : I) (x : I → Bool) => sign (x i) *
    ((C.taggedRows a).run (pairWorld x) k).avg (pairMean f i)
  have hz (i : I) : ∑ x, g i x = 0 := by
    have he (x : I → Bool) : g i (flip i x) = -g i x := by
      unfold g
      rw [flip_sign, C.zero_credit_tapes a ha hα (flip i x) x k, neg_mul]
    have hs := Equiv.sum_comp (flip i) (g i)
    simp_rw [he, sum_neg_distrib] at hs
    linarith
  simp_rw [pair_alignment]
  rw [← mul_sum, sum_comm]
  change 2 * (∑ i, ∑ x, g i x) = 0
  simp only [hz, sum_const_zero, mul_zero]

/-- Even unlimited paired data cannot guarantee positive pay at zero credit. -/
theorem zero_credit_floor (a : PairCommands I) (ha : ∀ i z, paired (a i z))
    (hα : C.α = 0) (k : ℕ) (f : I × Bool → Tape ((I × Bool) × Bool) k → ℝ)
    (n : ℝ) (hn : 0 ≤ n) :
    ∃ x : I → Bool, n * C.u ≤
      n * (C.u - C.u / d (I × Bool) *
        ∑ p, sign (pairWorld x p) * ((C.taggedRows a).run (pairWorld x) k).avg (f p)) := by
  have hx : ∃ x : I → Bool, (∑ p, sign (pairWorld x p) *
      ((C.taggedRows a).run (pairWorld x) k).avg (f p)) ≤ 0 := by
    by_contra! h
    exact (C.zero_credit_mean a ha hα k f).not_gt (sum_pos (fun x _ => h x) univ_nonempty)
  obtain ⟨x, hx⟩ := hx
  refine ⟨x, mul_le_mul_of_nonneg_left ?_ hn⟩
  have hy := mul_nonpos_of_nonneg_of_nonpos (div_nonneg C.hu.1 (d_pos (I × Bool)).le) hx
  linarith only [hy]

omit [Fintype I] [Nonempty I] in
private lemma pair_flip (a : I × Bool → Bool) (x : I → Bool) (j i : I) (b : Bool) :
    agree a (pairWorld (flip j x)) (i,b) =
      if i = j then -agree a (pairWorld x) (i,b) else agree a (pairWorld x) (i,b) := by
  by_cases h : i = j
  · subst i
    cases b <;> simp [agree]
  · simp [agree, pairWorld, flip, h]

/-- Only the two tags of pair j see a change. Together their mass is 1/m. -/
theorem paired_dist (a : I × Bool → Bool) (ha : paired a) (x : I → Bool) (j : I) :
    (C.joint a (pairWorld x)).dist (C.joint a (pairWorld (flip j x))) ≤
      2 * C.α^2 * C.u^2 / d I := by
  have step (i : I) (b : Bool) :
      (C.givenTag a (pairWorld x) (i,b)).dist (C.givenTag a (pairWorld (flip j x)) (i,b)) ≤
        if i = j then 2 * C.α^2 * C.u^2 else 0 := by
    apply (coin_dist _ _ _ _).trans
    rw [C.paired_cond a ha, C.paired_cond a ha, pair_flip]
    split
    · rw [show C.α * C.u * agree a (pairWorld x) (i,b) -
          C.α * C.u * -agree a (pairWorld x) (i,b) =
          2 * C.α * C.u * agree a (pairWorld x) (i,b) by ring, mul_pow, agree_sq]
      exact le_of_eq (by ring)
    · simp
  rw [joint, joint, Law.append_dist, Law.dist_self, zero_add, Fintype.sum_prod_type]
  calc
    _ ≤ ∑ i, ∑ b : Bool, (uniform (I × Bool)).p (i,b) *
        (if i = j then 2 * C.α^2 * C.u^2 else 0) := by
      refine sum_le_sum fun i _ => sum_le_sum fun b _ => ?_
      rw [← sq, Real.sq_sqrt ((uniform _).nonneg _)]
      exact mul_le_mul_of_nonneg_left (step i b) ((uniform _).nonneg _)
    _ = _ := by
      simp only [uniform, ← mul_sum, Fintype.sum_bool, sum_add_distrib, sum_ite_eq',
        mem_univ, ite_true, pair_dimension]
      ring

/-- Terminal predictions need not obey the input pairing. For some paired
point law they still lose at least half the informed payoff on each held use. -/
theorem paired_floor (a : PairCommands I) (ha : ∀ i z, paired (a i z)) (k : ℕ)
    (f : I × Bool → Tape ((I × Bool) × Bool) k → ℝ) (hf : ∀ p z, |f p z| ≤ 1)
    (hk : 8 * k * C.α^2 * C.u^2 ≤ d I) (n : ℝ) (hn : 0 ≤ n) :
    ∃ x : I → Bool, n * C.u / 2 ≤
      n * (C.u - C.u / d (I × Bool) *
        ∑ p, sign (pairWorld x p) * ((C.taggedRows a).run (pairWorld x) k).avg (f p)) := by
  have hp := d_pos I
  have hb : (k:ℝ) * (2 * C.α^2 * C.u^2 / d I) ≤ (1/2:ℝ)^2 := by
    rw [← mul_div_assoc, div_le_iff₀ hp]
    linarith
  obtain ⟨x, hx⟩ := held_floor (C.pairRows a) k (pairMean f) (pairMean_bound f hf) _
    (fun i z x j => C.paired_dist _ (ha i z) x j) hb (C.u / d I) n (div_nonneg C.hu.1 hp.le) hn
  rw [C.pair_run, mul_assoc n _ (Fintype.card I : ℝ),
    show C.u / d I * (Fintype.card I : ℝ) = C.u from div_mul_cancel₀ _ hp.ne'] at hx
  refine ⟨x, ?_⟩
  rw [pair_alignment, pair_dimension]
  exact hx.trans_eq (by ring)

end Channel

#print axioms pair_alignment
#print axioms Channel.paired_total
#print axioms Channel.paired_cond
#print axioms Channel.paired_dist
#print axioms Channel.paired_floor
#print axioms Channel.zero_credit_tapes
#print axioms Channel.zero_credit_mean
#print axioms Channel.zero_credit_floor

end
end TapeLimits.Component
