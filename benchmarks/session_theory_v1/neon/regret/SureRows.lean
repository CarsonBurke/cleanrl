import CreditSharing

/-!
# Sharing a fixed deterministic body across whole episode programs

A key is a fully observed physical state and command. Every visit to a
key returns the same joint response, including whatever determines the
pay. Each supplied episode program is a finite, possibly adaptive sequence
of such reads from a fixed reset. Its next key can depend on its entire
private memory. Different programs and times use the same response table.

If the episode's total varies across worlds still possible, there is a first
unsettled key common to their transcripts. Every possible full observation
settles it. This proof charges loss once per unresolved key, or to any other
nonnegative potential dropping by one whenever such a key is settled.

These are value bounds in the finite episodic Bayes model. The programs
are mathematical objects. No procedure for finding or simulating one is
needed. The physical keys themselves may form an infinite set, in which
case the literal count is replaced by a separate rank premise.
-/

open Finset
namespace SelfBootstrapRegret.EpisodicBayesModel.SureRows
noncomputable section

variable {Ω X O E Y : Type*} [Fintype Ω] [Fintype X] [Fintype O]

/-- Which worlds are still possible, with no probability threshold. -/
def Refines (b' b : Belief Ω) : Prop := ∀ ω, 0 < b'.p ω → 0 < b.p ω

def Fixed (b : Belief Ω) (f : Ω → Y) : Prop :=
  ∀ ω ν, 0 < b.p ω → 0 < b.p ν → f ω = f ν

theorem Fixed.mono {b' b : Belief Ω} {f : Ω → Y} (h : Fixed b f) (hr : Refines b' b) :
    Fixed b' f := fun ω ν hx hy => h ω ν (hr ω hx) (hr ν hy)

theorem live (b : Belief Ω) : ∃ ω, 0 < b.p ω := by
  by_contra! h
  have he := sum_nonpos (s := univ) (fun ω _ => h ω)
  linarith [b.sum_one]

/-- One complete deterministic program. The tree can include a different
    learning update after every observed response. -/
inductive Program (E Y : Type*) where
  | done : ℝ → Program E Y
  | read : E → (Y → Program E Y) → Program E Y

namespace Program

def result : Program E Y → (E → Y) → ℝ
  | .done r, _ => r
  | .read e next, f => result (next (f e)) f

/-- The transcript records each answer given along the actual path. -/
def tape : Program E Y → (E → Y) → List Y
  | .done _, _ => []
  | .read e next, f => f e :: tape (next (f e)) f

/-- A fixed initial segment can only end at a common first unresolved key.
    The witness is determined by that segment. -/
theorem first_key (p : Program E Y) (F : Ω → E → Y) (b : Belief Ω)
    (hp : ¬Fixed b (fun ω => p.result (F ω))) :
    ∃ e, ¬Fixed b (fun ω => F ω e) ∧
      ∀ ω ν, 0 < b.p ω → 0 < b.p ν → p.tape (F ω) = p.tape (F ν) → F ω e = F ν e := by
  obtain ⟨w, hw⟩ := live b
  induction p with
  | done r => exact False.elim (hp fun _ _ _ _ => rfl)
  | read e next ih =>
    by_cases hf : Fixed b (fun ω => F ω e)
    · have hval (ω : Ω) (hω : 0 < b.p ω) : F ω e = F w e := hf ω w hω hw
      have hu : ¬Fixed b (fun ω => (next (F w e)).result (F ω)) := by
        intro h
        apply hp
        intro ω ν hω hν
        change (next (F ω e)).result (F ω) = (next (F ν e)).result (F ν)
        rw [hval ω hω, hval ν hν]
        exact h ω ν hω hν
      obtain ⟨j, hj, ht⟩ := ih (F w e) hu
      refine ⟨j, hj, fun ω ν hω hν he => ht ω ν hω hν ?_⟩
      rw [tape, tape, hval ω hω, hval ν hν] at he
      exact (List.cons.inj he).2
    · refine ⟨e, hf, fun ω ν _ _ he => ?_⟩
      rw [tape, tape] at he
      exact (List.cons.inj he).1

end Program

/-- Observations may include arbitrary extra information, provided they
    determine the answers along the program that was actually executed. -/
structure Realizes (M : EpisodicBayesModel Ω X O) (F : Ω → E → Y) where
  prog : X → Program E Y
  pay : ∀ ω x, M.pay ω x = (prog x).result (F ω)
  observed : ∀ x o ω ν, 0 < M.lik ω x o → 0 < M.lik ν x o →
    (prog x).tape (F ω) = (prog x).tape (F ν)

/-- A sufficient way to count what is still open. -/
structure Budget (F : Ω → E → Y) (U : Belief Ω → ℝ) : Prop where
  nonneg : ∀ b, 0 ≤ U b
  mono : ∀ b' b, Refines b' b → U b' ≤ U b
  drops : ∀ b' b, Refines b' b → ∀ e,
    ¬Fixed b (fun ω => F ω e) → Fixed b' (fun ω => F ω e) → U b' + 1 ≤ U b

variable {M : EpisodicBayesModel Ω X O} {F : Ω → E → Y} {U : Belief Ω → ℝ}

variable [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

theorem posterior_support (b : Belief Ω) (x : X) (o : O)
    (ho : 0 < M.obsProb b x o) (ω : Ω) (hw : 0 < (M.post b x o).p ω) :
    0 < b.p ω ∧ 0 < M.lik ω x o := by
  simp only [post, ho.ne', ↓reduceDIte] at hw
  have h := (div_pos_iff_of_pos_right ho).mp hw
  exact ⟨pos_of_mul_pos_left h (M.lik_nonneg ω x o), pos_of_mul_pos_right h (b.nonneg ω)⟩

theorem posterior_refines (M : EpisodicBayesModel Ω X O) (b : Belief Ω) (x : X) (o : O) :
    Refines (M.post b x o) b := by
  rcases (M.obsProb_nonneg b x o).eq_or_lt with hz | hp
  · simp only [post, hz.symm, ↓reduceDIte]
    exact fun _ h => h
  · exact fun ω h => (posterior_support b x o hp ω h).1

theorem settles_key (D : Realizes M F) (b : Belief Ω) (x : X)
    (hx : ¬Fixed b (fun ω => M.pay ω x)) :
    ∃ e, ¬Fixed b (fun ω => F ω e) ∧
      ∀ o, 0 < M.obsProb b x o → Fixed (M.post b x o) (fun ω => F ω e) := by
  simp only [D.pay] at hx
  obtain ⟨e, he, ht⟩ := (D.prog x).first_key F b hx
  refine ⟨e, he, ?_⟩
  intro o ho ω ν hω hν
  have h₁ := posterior_support b x o ho ω hω
  have h₂ := posterior_support b x o ho ν hν
  exact ht ω ν h₁.1 h₂.1 (D.observed x o ω ν h₁.2 h₂.2)

/-- It suffices to bound within-world differences. Common unknown pay
    levels may be arbitrary. -/
def RangeBound (M : EpisodicBayesModel Ω X O) (B : ℝ) : Prop :=
  ∀ ω x y, M.pay ω y ≤ M.pay ω x + B

variable {B : ℝ}

omit [Nonempty Ω] [Nonempty O] [DecidableEq Ω] [DecidableEq X] [DecidableEq O] in
theorem shortfall_le (hB : RangeBound M B) (b : Belief Ω) (x : X) :
    M.bestWorldPay b - M.meanPay b x ≤ B := by
  apply sub_le_iff_le_add'.mpr
  unfold bestWorldPay
  calc
    _ ≤ ∑ ω, b.p ω * (M.pay ω x + B) := by
      refine sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (b.nonneg ω)
      exact sup'_le _ _ fun y _ => hB ω x y
    _ = _ := by
      simp only [mul_add, sum_add_distrib, ← sum_mul, b.sum_one, one_mul, meanPay]

theorem after_mono (hU : Budget F U) (b : Belief Ω) (x : X) :
    M.after U b x ≤ U b := by
  calc
    _ ≤ ∑ o, M.obsProb b x o * U b := sum_le_sum fun o _ =>
      mul_le_mul_of_nonneg_left (hU.mono _ _ (posterior_refines M b x o))
        (M.obsProb_nonneg b x o)
    _ = _ := by rw [← sum_mul, M.obsProb_sum_one, one_mul]

/-- Every program with unresolved pay resolves at least one key. -/
theorem after_open (D : Realizes M F) (hU : Budget F U) (b : Belief Ω) (x : X)
    (hx : ¬Fixed b (fun ω => M.pay ω x)) :
    M.after U b x + 1 ≤ U b := by
  obtain ⟨e, he, hf⟩ := settles_key D b x hx
  have h1 : M.after U b x ≤ U b - 1 := by
    calc
      _ ≤ ∑ o, M.obsProb b x o * (U b - 1) := by
        refine sum_le_sum fun o _ => ?_
        rcases (M.obsProb_nonneg b x o).eq_or_lt with hz | hp
        · rw [← hz, zero_mul, zero_mul]
        exact mul_le_mul_of_nonneg_left
          (le_sub_iff_add_le.mpr (hU.drops _ _ (posterior_refines _ _ _ _) e he (hf o hp))) hp.le
      _ = _ := by rw [← sum_mul, M.obsProb_sum_one, one_mul]
  linarith

omit [Nonempty Ω] [Nonempty X] [Nonempty O]
    [DecidableEq Ω] [DecidableEq X] [DecidableEq O] in
theorem fixed_mean (b : Belief Ω) (x : X) (hf : Fixed b (fun ω => M.pay ω x))
    (w : Ω) (hw : 0 < b.p w) : M.meanPay b x = M.pay w x := by
  calc
    _ = ∑ ω, b.p ω * M.pay w x := by
      refine sum_congr rfl fun ω _ => ?_
      rcases (b.nonneg ω).eq_or_lt with hz | hp
      · rw [← hz, zero_mul, zero_mul]
      rw [show M.pay ω x = M.pay w x from hf ω w hp hw]
    _ = _ := by rw [← sum_mul, b.sum_one, one_mul]

theorem settled (b : Belief Ω) (hs : ∀ x, Fixed b (fun ω => M.pay ω x)) :
    M.bestWorldPay b = M.greedyPay b := by
  apply le_antisymm
  · calc
      _ ≤ ∑ ω, b.p ω * M.greedyPay b := by
        unfold bestWorldPay
        refine sum_le_sum fun ω _ => ?_
        rcases (b.nonneg ω).eq_or_lt with hz | hp
        · rw [← hz, zero_mul, zero_mul]
        refine mul_le_mul_of_nonneg_left (sup'_le _ _ fun y _ => ?_) hp.le
        rw [← fixed_mean b y (hs y) ω hp]
        exact M.meanPay_le_greedyPay b y
      _ = _ := by rw [← sum_mul, b.sum_one, one_mul]
  · rw [← M.meanPay_greedyAct b]
    exact M.meanPay_le_bestWorldPay b _

/-- A value certificate. The first case in the proof charges every
    unsettled program. The second case has zero informed advantage. -/
theorem price (D : Realizes M F) (hU : Budget F U) (hB : RangeBound M B) (hb : 0 ≤ B)
    (b : Belief Ω) :
    ∃ x, M.bestWorldPay b - M.meanPay b x ≤ B * (U b - M.after U b x) := by
  by_cases hs : ∀ x, Fixed b (fun ω => M.pay ω x)
  · refine ⟨M.greedyAct b, ?_⟩
    rw [settled b hs, M.meanPay_greedyAct, sub_self]
    exact mul_nonneg hb (sub_nonneg.mpr (after_mono hU _ _))
  · push Not at hs
    obtain ⟨x, hx⟩ := hs
    refine ⟨x, (shortfall_le hB b x).trans (le_mul_of_one_le_right hb ?_)⟩
    linarith [after_open D hU b x hx]

theorem priced (D : Realizes M F) (hU : Budget F U) (hB : RangeBound M B) (hb : 0 ≤ B) :
    M.Priced (B^2) U := by
  intro b
  obtain ⟨x, hx⟩ := price D hU hB hb b
  let q := fun y => if x = y then (1 : ℝ) else 0
  have hq : ∀ y, 0 ≤ q y := by intro y; unfold q; split <;> norm_num
  refine ⟨q, hq, by simp [q], ?_, ?_⟩
  · simpa [q, ite_mul] using after_mono (M:=M) hU b x
  · simp only [q, ite_mul, one_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]
    apply Real.le_sqrt_of_sq_le
    have h0 := sub_nonneg.mpr (M.meanPay_le_bestWorldPay b x)
    calc
      _ ≤ B * (M.bestWorldPay b - M.meanPay b x) := by
        rw [sq]
        exact mul_le_mul_of_nonneg_right (shortfall_le hB _ _) h0
      _ ≤ _ := (mul_le_mul_of_nonneg_left hx hb).trans_eq (by ring)

/-- A linear potential pays for an unsettled physical key once in the
    entire life. This can improve on the square-root bound at long lives. -/
theorem total_regret (D : Realizes M F) (hU : Budget F U) (hB : RangeBound M B)
    (hb : 0 ≤ B) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ B * U b := by
  induction L generalizing b with
  | zero => rw [M.bayesRegret_zero]; exact mul_nonneg hb (hU.nonneg b)
  | succ L ih =>
    obtain ⟨x, hx⟩ := price D hU hB hb b
    refine (M.regret_step L b x).trans ?_
    have hs : (∑ o, M.obsProb b x o * M.bayesRegret L (M.post b x o)) ≤ B * M.after U b x := by
      rw [after, mul_sum]
      refine sum_le_sum fun o _ => ?_
      rw [mul_left_comm B]
      exact mul_le_mul_of_nonneg_left (ih _) (M.obsProb_nonneg _ _ _)
    linarith

theorem bounded_life (D : Realizes M F) (hU : Budget F U) (hB : RangeBound M B)
    (hb : 0 ≤ B) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ B * min (L : ℝ) (U b) := by
  rw [mul_min_of_nonneg _ _ hb]
  refine le_min ?_ (total_regret D hU hB hb L b)
  have hW := M.learningValue_nonneg L b
  unfold G at hW
  have h0 := shortfall_le hB b (M.greedyAct b)
  rw [M.meanPay_greedyAct] at h0
  unfold bayesRegret
  linarith [mul_le_mul_of_nonneg_left h0 (Nat.cast_nonneg L)]

section Counting
omit [Nonempty Ω] [Nonempty X] [Nonempty O] [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

/-- The literal unresolved table, with one key for all times and programs. -/
def openKeys [Fintype E] (F : Ω → E → Y) (b : Belief Ω) : Finset E := by
  classical
  exact univ.filter fun e => ¬Fixed b (fun ω => F ω e)

theorem keys_budget [Fintype E] (F : Ω → E → Y) :
    Budget F (fun b => ((openKeys F b).card : ℝ)) := by
  classical
  have he (b : Belief Ω) (e : E) : e ∈ openKeys F b ↔ ¬Fixed b (fun ω => F ω e) := by
    simp [openKeys]
  have hs (b' b : Belief Ω) (hr : Refines b' b) : openKeys F b' ⊆ openKeys F b :=
    fun e hm => (he b e).mpr fun hf => (he b' e).mp hm (hf.mono hr)
  constructor
  · exact fun _ => Nat.cast_nonneg _
  · intro b' b hr
    exact_mod_cast card_le_card (hs b' b hr)
  · intro b' b hr e h1 h2
    have hlt := card_lt_card (show openKeys F b' ⊂ openKeys F b from
      ⟨hs b' b hr, fun h => (he b' e).mp (h ((he b e).mpr h1)) h2⟩)
    exact_mod_cast Nat.succ_le_of_lt hlt

variable {V W : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup W] [Module ℝ W]

/-- Remaining parameter directions, after conditioning on any actual history. -/
def directions (θ : Ω → V) (b : Belief Ω) : Submodule ℝ V :=
  Submodule.span ℝ {v | ∃ ω ν, 0 < b.p ω ∧ 0 < b.p ν ∧ θ ω - θ ν = v}

/-- Each physical key may report a whole vector. Only the equivalence of
    exact answers is needed. In particular F may include any known offset
    and an injective encoding of the vector. -/
def LinearRows (F : Ω → E → Y) (θ : Ω → V) (K : E → V →ₗ[ℝ] W) : Prop :=
  ∀ e ω ν, F ω e = F ν e ↔ K e (θ ω - θ ν) = 0

theorem linear_budget (θ : Ω → V) (K : E → V →ₗ[ℝ] W)
    (h : LinearRows F θ K) :
    Budget F (fun b => (Module.finrank ℝ (directions θ b) : ℝ)) := by
  have hs (b' b : Belief Ω) (hr : Refines b' b) : directions θ b' ≤ directions θ b := by
    apply Submodule.span_mono
    rintro x ⟨ω, ν, hw, hn, rfl⟩
    exact ⟨ω, ν, hr _ hw, hr _ hn, rfl⟩
  have hc (b : Belief Ω) (e : E) :
      Fixed b (fun ω => F ω e) ↔ directions θ b ≤ LinearMap.ker (K e) := by
    rw [directions, Submodule.span_le]
    constructor
    · intro hf
      rintro v ⟨ω, ν, hw, hn, rfl⟩
      exact (h e ω ν).mp (hf ω ν hw hn)
    · intro hle ω ν hw hn
      exact (h e ω ν).mpr (hle (show θ ω - θ ν ∈ {v | ∃ w u,
          0 < b.p w ∧ 0 < b.p u ∧ θ w - θ u = v} from ⟨ω, ν, hw, hn, rfl⟩))
  constructor
  · exact fun _ => Nat.cast_nonneg _
  · intro b' b hr
    exact_mod_cast Submodule.finrank_mono (hs b' b hr)
  · intro b' b hr e h1 h2
    have hlt : directions θ b' < directions θ b :=
      lt_of_le_not_ge (hs b' b hr) fun hle =>
        h1 ((hc b e).mpr (hle.trans ((hc b' e).mp h2)))
    exact_mod_cast Nat.succ_le_of_lt (Submodule.finrank_lt_finrank_of_lt hlt)

end Counting

theorem finite_table [Fintype E] (D : Realizes M F) (hB : RangeBound M B)
    (hb : 0 ≤ B) (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ B * min (L : ℝ) (openKeys F b).card :=
  bounded_life D (keys_budget F) hB hb L b

/-- The number of keys can be infinite when they give linear readings
    from the same finite-dimensional body parameter. -/
theorem finite_rank {V W : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V]
    [AddCommGroup W] [Module ℝ W] (D : Realizes M F) (hB : RangeBound M B)
    (hb : 0 ≤ B) (θ : Ω → V) (K : E → V →ₗ[ℝ] W) (h : LinearRows F θ K)
    (L : ℕ) (b : Belief Ω) :
    M.bayesRegret L b ≤ B * min (L : ℝ) (Module.finrank ℝ (directions θ b)) :=
  bounded_life D (linear_budget θ K h) hB hb L b

#print axioms Program.first_key
#print axioms settles_key
#print axioms after_open
#print axioms priced
#print axioms bounded_life
#print axioms finite_table
#print axioms finite_rank

end
end SelfBootstrapRegret.EpisodicBayesModel.SureRows
