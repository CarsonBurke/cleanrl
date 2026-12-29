import MovingHinges
import BootstrappedLearnerError

/-!
# One claim parameter can produce arbitrarily many independent defects

The body and the horizon are fixed. Safe pays zero without news. Reveal
pays the hidden sign and shows it. Each claim is a scalar multiple of the
same function of belief and time, anchored at both zero and one episode.
The maximum in the bootstrap operator moves the breakpoint as the scalar
changes. Exact linear predictions of the resulting defects on the whole
prior interval require arbitrarily large feature dimension.
-/

open Finset SelfBootstrapRegret SelfBootstrapRegret.EpisodicBayesModel
namespace ClaimKinks

noncomputable section

abbrev Prior := Set.Ioo (0 : ℝ) (1/2)

def body : EpisodicBayesModel Bool Bool Bool where
  pay ω x := if x then (if ω then 1 else -1) else 0
  lik ω x o := if o = (if x then ω else false) then 1 else 0
  lik_nonneg := by intros; split_ifs <;> norm_num
  lik_sum := by intros; simp

def prior (p : Prior) : Belief Bool where
  p ω := if ω then p else 1 - (p : ℝ)
  nonneg ω := by cases ω <;> simp <;> linarith [p.property.1, p.property.2]
  sum_one := by simp

def claim (w : ℝ) (j : ℕ) (b : Belief Bool) :=
  w * ((j - 1 : ℕ) : ℝ) * min (b.p true) (1 - b.p true)

theorem anchors (w : ℝ) (b : Belief Bool) : claim w 0 b = 0 ∧ claim w 1 b = 0 := by
  simp [claim]

private lemma sup_bool (f : Bool → ℝ) :
    univ.sup' univ_nonempty f = max (f false) (f true) := by
  refine le_antisymm (sup'_le _ _ fun x _ => ?_)
    (max_le (le_sup' f (mem_univ false)) (le_sup' f (mem_univ true)))
  cases x
  · exact le_max_left _ _
  · exact le_max_right _ _

lemma safe_mean (b : Belief Bool) : body.meanPay b false = 0 := by simp [meanPay, body]

lemma reveal_mean (b : Belief Bool) : body.meanPay b true = 2 * b.p true - 1 := by
  have h := b.sum_one
  rw [Fintype.sum_bool] at h
  simp [meanPay, body]
  linarith

lemma greedy (b : Belief Bool) : body.greedyPay b = max 0 (2 * b.p true - 1) := by
  rw [greedyPay, sup_bool, safe_mean, reveal_mean]

theorem evpi_eq (b : Belief Bool) : body.evpi b = min (b.p true) (1 - b.p true) := by
  have hb : body.bestWorldPay b = b.p true := by
    simp only [bestWorldPay, Fintype.sum_bool, sup_bool]
    norm_num [body]
  rw [evpi, hb, greedy]
  simp only [max_def, min_def]
  split_ifs <;> linarith

theorem claim_bounds {w : ℝ} (hw : w ∈ Set.Icc (0 : ℝ) 1) (j : ℕ) (b : Belief Bool) :
    0 ≤ claim w j b ∧ claim w j b ≤ ((j - 1 : ℕ) : ℝ) * body.evpi b := by
  rw [claim, ← evpi_eq, mul_assoc]
  have h := mul_nonneg (Nat.cast_nonneg (α := ℝ) (j - 1)) (body.evpi_nonneg b)
  exact ⟨mul_nonneg hw.1 h, mul_le_of_le_one_left h hw.2⟩

theorem evpi_prior (p : Prior) : body.evpi (prior p) = p := by
  rw [evpi_eq]
  change min (p : ℝ) (1 - (p : ℝ)) = _
  exact min_eq_left (by linarith [p.property.2])

lemma greedy_prior (p : Prior) : body.greedyPay (prior p) = 0 := by
  rw [greedy]
  exact max_eq_left (by change 2 * (p : ℝ) - 1 ≤ 0; linarith [p.property.2])

lemma safe_after (b : Belief Bool) (f : Belief Bool → ℝ) : body.after f b false = f b := by
  have ho : body.obsProb b false false = 1 := by
    simpa [obsProb, body] using b.sum_one
  have hn : body.obsProb b false true = 0 := by simp [obsProb, body]
  have hp : body.post b false false = b := by
    ext i
    rw [post, dite_eq_right (by rw [ho]; norm_num)]
    simp only [ho]
    simp [body]
  rw [after, Fintype.sum_bool, ho, hn, hp, zero_mul, one_mul, zero_add]

lemma reveal_after (b : Belief Bool) (f : Belief Bool → ℝ) :
    body.after f b true = b.p true * f (pointBelief true) + b.p false * f (pointBelief false) := by
  have ho (o : Bool) : body.obsProb b true o = b.p o := by cases o <;> simp [obsProb, body]
  have ht (o : Bool) : body.obsProb b true o * f (body.post b true o) = b.p o * f (pointBelief o) := by
    rw [ho]
    by_cases hz : b.p o = 0
    · simp [hz]
    have hp : body.post b true o = pointBelief o := by
      ext i
      rw [post, dite_eq_right (by rwa [ho])]
      simp only [ho]
      by_cases hi : i = o
      · subst i
        simp [body, hz, pointBelief]
      · simp [body, pointBelief, hi, Ne.symm hi]
    rw [hp]
  rw [after, Fintype.sum_bool, ht, ht]

private lemma yield_eq (b : Belief Bool) (x : Bool) :
    body.expLearnYield b x = body.after body.greedyPay b x - body.greedyPay b :=
  body.expLearnYield_eq b x

theorem safe_score (w : ℝ) (p : Prior) : body.Qhat (claim w) 2 (prior p) false = w * p := by
  rw [Qhat, adv, safe_mean, yield_eq, safe_after, safe_after, greedy_prior, claim, ← evpi_eq, evpi_prior]
  norm_num

theorem reveal_score (w : ℝ) (p : Prior) : body.Qhat (claim w) 2 (prior p) true = 4 * p - 1 := by
  rw [Qhat, adv, reveal_mean, yield_eq, reveal_after, reveal_after, greedy_prior]
  norm_num [greedy, pointBelief, claim, prior]
  ring

/-- Underestimation defect at three episodes, with two left after the first observation. -/
def defect (w : ℝ) (p : Prior) := body.T_boot (claim w) 2 (prior p) - claim w 3 (prior p)

theorem defect_eq (w : ℝ) (p : Prior) : defect w p = MovingHinges.slack w p := by
  rw [defect, T_boot, sup_bool, safe_score, reveal_score, claim, ← evpi_eq, evpi_prior]
  rw [MovingHinges.slack, show ((3 - 1 : ℕ) : ℝ) = 2 by norm_num, mul_comm w (2 : ℝ)]

variable {ι : Type} [Fintype ι] (w : ι → ℝ)
    (hw : ∀ i, w i ∈ Set.Ioo (0 : ℝ) 1) (hinj : Function.Injective w)
include hw hinj

theorem independent : LinearIndependent ℝ (fun i => defect (w i)) := by
  rw [show (fun i => defect (w i)) = (fun i p => MovingHinges.slack (w i) (p : Prior)) from
    funext fun i => funext (defect_eq (w i))]
  exact MovingHinges.independent w hw hinj

/-- Each claim may have its own linear readout, but all use the same features. -/
theorem feature_dimension {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (φ : Prior → V) (readout : ι → Module.Dual ℝ V)
    (fit : ∀ i p, defect (w i) p = readout i (φ p)) :
    Fintype.card ι ≤ Module.finrank ℝ V := by
  let eval : Module.Dual ℝ V →ₗ[ℝ] (Prior → ℝ) :=
    { toFun := fun l p => l (φ p)
      map_add' := by intros; rfl
      map_smul' := by intros; rfl }
  have hl : LinearIndependent ℝ readout := by
    apply LinearIndependent.of_comp eval
    rw [show eval ∘ readout = (fun i => defect (w i)) from
      funext fun i => funext fun p => (fit i p).symm]
    exact independent w hw hinj
  simpa only [Subspace.dual_finrank_eq] using hl.fintype_card_le_finrank

omit hw hinj in
/-- No fixed finite-dimensional features admit exact linear readouts for all weights. -/
theorem no_fixed_features {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    (φ : Prior → V) :
    ¬ ∀ a ∈ Set.Ioo (0 : ℝ) 1, ∃ l : Module.Dual ℝ V, ∀ p, defect a p = l (φ p) := by
  intro h
  let e := Set.Infinite.natEmbedding _ (Set.Ioo_infinite (show (0 : ℝ) < 1 by norm_num))
  let a := fun i : Fin (Module.finrank ℝ V + 1) => (e i.val : ℝ)
  have ha (i) : a i ∈ Set.Ioo (0 : ℝ) 1 := (e i.val).property
  have hi : Function.Injective a := fun _ _ he => Fin.ext (e.injective (Subtype.ext he))
  choose readout fit using fun i => h (a i) (ha i)
  have hd := feature_dimension a ha hi φ readout fit
  rw [Fintype.card_fin] at hd
  exact Nat.not_succ_le_self _ hd

end

#print axioms anchors
#print axioms evpi_eq
#print axioms claim_bounds
#print axioms defect_eq
#print axioms independent
#print axioms feature_dimension
#print axioms no_fixed_features

end ClaimKinks
