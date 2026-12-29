import SureRows
import SurpriseBill

/-!
# Charging a deterministic key by its effect on a fixed program

Consider a physical response table used by every episode program. Assume
changing key e alone shifts the total of each fixed program by at most w e,
including all consequences for later actions and visits. This must hold on
hybrids of compatible tables. A product prior on tables is unnecessary.

The bound is the sum of w over keys whose replies are still undetermined.
The proof replaces only the replies fixed by the actual transcript. It
never assumes an additive decomposition of return. A bound on the change
of the *best* total would be insufficient even for a single unknown sign.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel
noncomputable section
variable {Ω X O : Type*} [Fintype Ω] [Fintype X] [Fintype O]
    [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]
    {M : EpisodicBayesModel Ω X O} {U : Belief Ω → ℝ} {ε : ℝ}

/-- A constant in the actual world may be taken outside its observation
    average. This version also allows fresh, fully recorded outcome noise. -/
theorem after_by_world (b : Belief Ω) (x : X) (U : Belief Ω → ℝ) :
    M.after U b x = ∑ ω, b.p ω * ∑ o, M.lik ω x o * U (M.post b x o) := by
  simp only [after, obsProb, sum_mul, mul_sum, mul_assoc]
  rw [sum_comm]

/-- Pathwise or conditional control of the fallback error is enough for a
    value bound. The same supplied x is compared in the two worlds. -/
theorem billed_of_observation
    (ht : ∀ b ν x, 0 < b.p ν → ∀ ω, 0 < b.p ω →
      M.pay ν x - M.pay ω x ≤
        ε + (U b - ∑ o, M.lik ω x o * U (M.post b x o))) :
    M.Billed ε U := by
  intro b ν x hν
  rw [after_by_world, meanPay]
  have hl (ω : Ω) :
      b.p ω * M.pay ν x - b.p ω * M.pay ω x ≤
        b.p ω * ε + (b.p ω * U b - b.p ω * ∑ o, M.lik ω x o * U (M.post b x o)) := by
    rcases (b.nonneg ω).eq_or_lt with h0 | hp
    · simp [← h0]
    simpa only [mul_sub, mul_add] using mul_le_mul_of_nonneg_left (ht b ν x hν ω hp) hp.le
  have hs := sum_le_sum (s := univ) (fun ω _ => hl ω)
  rw [sum_sub_distrib, sum_add_distrib, sum_sub_distrib, ← sum_mul, ← sum_mul,
      ← sum_mul, b.sum_one, one_mul, one_mul, one_mul] at hs
  exact hs

theorem billed_of_path
    (ht : ∀ b ν x, 0 < b.p ν → ∀ ω, 0 < b.p ω → ∀ o, 0 < M.lik ω x o →
      M.pay ν x - M.pay ω x ≤ ε + (U b - U (M.post b x o))) :
    M.Billed ε U := by
  apply billed_of_observation
  intro b ν x hν ω hω
  have hl (o : O) : M.lik ω x o * (M.pay ν x - M.pay ω x) ≤
      M.lik ω x o * (ε + U b) - M.lik ω x o * U (M.post b x o) := by
    rcases (M.lik_nonneg ω x o).eq_or_lt with h0 | hp
    · simp [← h0]
    rw [← mul_sub, add_sub_assoc]
    exact mul_le_mul_of_nonneg_left (ht b ν x hν ω hω o hp) hp.le
  have hs := sum_le_sum (s := univ) (fun o _ => hl o)
  rw [sum_sub_distrib, ← sum_mul, ← sum_mul, M.lik_sum, one_mul, one_mul, add_sub_assoc] at hs
  exact hs

namespace SureRows
variable {E Y : Type*} {F : Ω → E → Y}

omit [Nonempty Ω] [DecidableEq Ω] in
/-- A table agreeing on all settled answers gives the same actual return,
    even if the table as a whole is outside the support of the prior. -/
theorem Program.same_result (p : Program E Y) (F : Ω → E → Y) (b : Belief Ω)
    (ω : Ω)
    (ht : ∀ ν, 0 < b.p ν → p.tape (F ν) = p.tape (F ω))
    (g : E → Y) (hg : ∀ e, Fixed b (fun ν => F ν e) → g e = F ω e) :
    p.result g = p.result (F ω) := by
  induction p with
  | done r => rfl
  | read e next ih =>
    have he (ν : Ω) (hν : 0 < b.p ν) : F ν e = F ω e := by
      have hm := ht ν hν
      rw [tape, tape] at hm
      exact (List.cons.inj hm).1
    have hf : Fixed b (fun ν => F ν e) :=
      fun ν u hν hu => (he ν hν).trans (he u hu).symm
    rw [result, result, hg e hf]
    apply ih (F ω e)
    intro ν hν
    have hm := ht ν hν
    rw [tape, tape, he ν hν] at hm
    exact (List.cons.inj hm).2

variable [DecidableEq E]

def patch (f g : E → Y) (s : Finset E) (e : E) := if e ∈ s then g e else f e

/-- The total swing for changing several entries is controlled by telescoping
    on hybrid tables. -/
theorem hybrid_charge (J : (E → Y) → ℝ) (w : E → ℝ)
    (hw : ∀ e f g, (∀ j, j ≠ e → f j = g j) → J f - J g ≤ w e)
    (f g : E → Y) (s : Finset E) :
    J f - J (patch f g s) ≤ ∑ e ∈ s, w e := by
  induction s using Finset.induction_on with
  | empty =>
    have he : patch f g ∅ = f := funext fun _ => by simp [patch]
    simp [he]
  | @insert e s he ih =>
    have hstep : J (patch f g s) - J (patch f g (insert e s)) ≤ w e := by
      apply hw
      intro j hj
      simp [patch, hj]
    rw [sum_insert he]
    linarith

variable [Fintype E]

def remaining (F : Ω → E → Y) (w : E → ℝ) (b : Belief Ω) :=
  ∑ e ∈ openKeys F b, w e

/-- A positively likely realized outcome leaves its own world possible. -/
theorem posterior_positive (b : Belief Ω) (x : X) (ω : Ω) (hω : 0 < b.p ω)
    (o : O) (ho : 0 < M.lik ω x o) :
    0 < M.obsProb b x o ∧ 0 < (M.post b x o).p ω := by
  have hp : 0 < M.obsProb b x o := by
    apply (mul_pos hω ho).trans_le
    exact single_le_sum (f := fun u => b.p u * M.lik u x o)
      (fun u _ => mul_nonneg (b.nonneg u) (M.lik_nonneg u x o)) (mem_univ ω)
  refine ⟨hp, ?_⟩
  simp only [post, hp.ne', ↓reduceDIte]
  exact div_pos (mul_pos hω ho) hp

/-- It is enough for this inequality to hold along hybrids in the proof.
    The hypothesis here uses a single bound on each key for all programs
    and all tables, independent of how the suffix changes. -/
def Swing (D : Realizes M F) (w : E → ℝ) : Prop :=
  ∀ x e f g, (∀ j, j ≠ e → f j = g j) → (D.prog x).result f - (D.prog x).result g ≤ w e

theorem weighted_bill (D : Realizes M F) (w : E → ℝ) (hs : Swing D w) :
    M.Billed 0 (remaining F w) := by
  classical
  apply billed_of_path
  intro b ν x hν ω hω o ho
  obtain ⟨hm, hp⟩ := posterior_positive b x ω hω o ho
  let b' := M.post b x o
  have ht (z : Ω) (hz : 0 < b'.p z) : (D.prog x).tape (F z) = (D.prog x).tape (F ω) :=
    D.observed x o z ω (posterior_support b x o hm z hz).2 ho
  let s := openKeys F b \ openKeys F b'
  have hk (p : Belief Ω) (e : E) :
      e ∈ openKeys F p ↔ ¬Fixed p (fun z => F z e) := by simp [openKeys]
  have hsub : openKeys F b' ⊆ openKeys F b :=
    fun e he => (hk b e).mpr fun h =>
      (hk b' e).mp he (h.mono (posterior_refines M b x o))
  have hg : ∀ e, Fixed b' (fun z => F z e) → patch (F ν) (F ω) s e = F ω e := by
    intro e he
    by_cases h : Fixed b (fun z => F z e)
    · have hnot : e ∉ s := fun m => (hk b e).mp (mem_sdiff.mp m).1 h
      simp only [patch, hnot, ite_false]
      exact h ν ω hν hω
    · have hin : e ∈ s := mem_sdiff.mpr ⟨(hk b e).mpr h, fun m => (hk b' e).mp m he⟩
      simp [patch, hin]
  have hg' := (D.prog x).same_result F b' ω ht _ hg
  have hi := hybrid_charge (D.prog x).result w (hs x) (F ν) (F ω) s
  rw [hg'] at hi
  have hu : ∑ e ∈ s, w e = remaining F w b - remaining F w b' :=
    eq_sub_of_add_eq (sum_sdiff hsub)
  rw [hu] at hi
  rw [D.pay, D.pay, zero_add]
  exact hi

theorem weighted_regret (D : Realizes M F) (w : E → ℝ) (hw : ∀ e, 0 ≤ w e)
    (hs : Swing D w) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ ∑ e ∈ openKeys F b, w e := by
  have hn : ∀ p, 0 ≤ remaining F w p := fun _ => sum_nonneg fun e _ => hw e
  simpa only [mul_zero, add_zero, remaining] using M.regret_le_bill hn (weighted_bill D w hs) L b

/-- A world-dependent level is allowed if the adjusted returns themselves
    factor through the observed rows of a program. -/
theorem adjusted_regret (c : Ω → ℝ) (D : Realizes (M.levelled c) F)
    (w : E → ℝ) (hw : ∀ e, 0 ≤ w e) (hs : Swing D w) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ ∑ e ∈ openKeys F b, w e := by
  rw [← M.levelled_regret c]
  exact weighted_regret D w hw hs L b

#print axioms billed_of_observation
#print axioms billed_of_path
#print axioms hybrid_charge
#print axioms weighted_bill
#print axioms weighted_regret
#print axioms adjusted_regret

end SureRows
end
end SelfBootstrapRegret.EpisodicBayesModel
