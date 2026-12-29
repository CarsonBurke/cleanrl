import NoiselessRead

/-!
# One exact row for a whole changing program

A physical state s and an issued act a determine pay and landing. The
memory b can include all the actor weights, retained evidence and any
persistent random seed. Its update is a given function of memory and
the lived row. The actor at the next place reads the updated b.

The only averaging below is over a supplied finite law of the program's
next command, at the actual landing. A deterministic program is the
one-element case. There is no averaging over fitted transitions. The
recursion defines what the equations mean on the true body.

A row produced by another program can still impose simultaneous
restrictions at different memories and lengths. This requires pay and
landing to be functions of the observed physical state and act alone.
No assertion of linear realizability follows from determinism.
-/

namespace ProgramRows
noncomputable section
open scoped RealInnerProductSpace
open NoiselessRead

structure Row (S A : Type*) where
  state : S
  act : A
  pay : ℝ
  land : S

structure Body (S A : Type*) where
  pay : S → A → ℝ
  land : S → A → S

/-- In write the clock counts the present row. In act the clock counts
the remaining budget at that act. Only a dummy act is needed at zero. -/
structure Program (S A B J : Type*) [Fintype J] where
  write : ℕ → B → Row S A → B
  act : ℕ → S → B → J → A
  prob : ℕ → S → B → J → ℝ
  nonneg : ∀ h s b j, 0 ≤ prob h s b j
  total : ∀ h s b, ∑ j, prob h s b j = 1

variable {S A B J : Type*} [Fintype J]

def deterministic (write : ℕ → B → Row S A → B) (act : ℕ → S → B → A) :
    Program S A B Unit where
  write := write
  act h s b _ := act h s b
  prob _ _ _ _ := 1
  nonneg _ _ _ _ := zero_le_one
  total _ _ _ := by simp

def Body.row (D : Body S A) (s : S) (a : A) : Row S A := ⟨s,a,D.pay s a,D.land s a⟩

def Body.Lived (D : Body S A) (r : Row S A) := D.row r.state r.act = r

theorem Body.real (D : Body S A) (s : S) (a : A) : D.Lived (D.row s a) := rfl

variable (D : Body S A) (P : Program S A B J)

/-- The continuation reads the row after it has been written. -/
def later {F : Type*} [AddCommMonoid F] [Module ℝ F] (v : S → B → A → F)
    (h : ℕ) (b : B) (r : Row S A) : F :=
  let b' := P.write (h+1) b r
  ∑ j, P.prob h r.land b' j • v r.land b' (P.act h r.land b' j)

def Q : ℕ → S → B → A → ℝ
  | 0, _, _, _ => 0
  | h+1, s, b, a =>
    D.pay s a + later P (Q h) h b (D.row s a)

theorem one_row {r : Row S A} (hr : D.Lived r) (h : ℕ) (b : B) :
    Q D P (h+1) r.state b r.act = r.pay + later P (Q D P h) h b r := by
  rw [Q]
  have he : D.pay r.state r.act = r.pay := congrArg Row.pay hr
  rw [he, hr]

theorem det_row (write : ℕ → B → Row S A → B) (act : ℕ → S → B → A)
    {r : Row S A} (hr : D.Lived r) (h : ℕ) (b : B) :
    let program := deterministic write act
    let b' := write (h+1) b r
    Q D program (h+1) r.state b r.act =
      r.pay + Q D program h r.land b' (act h r.land b') := by
  dsimp only
  rw [one_row D _ hr]
  simp [later, deterministic]

/-- V obeys the same equality when the act on the row is the one
the deterministic program would issue at this memory. -/
def V (write : ℕ → B → Row S A → B) (act : ℕ → S → B → A)
    (n : ℕ) (s : S) (b : B) := Q D (deterministic write act) n s b (act n s b)

theorem det_life (write : ℕ → B → Row S A → B) (act : ℕ → S → B → A)
    {r : Row S A} (hr : D.Lived r) (h : ℕ) (b : B) (ha : act (h+1) r.state b = r.act) :
    V D write act (h+1) r.state b =
      r.pay + V D write act h r.land (write (h+1) b r) := by
  unfold V
  rw [ha]
  exact det_row D write act hr h b

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

structure Features (S A B E : Type*) [Zero E] where
  φ : ℕ → S → B → A → E
  terminal : ∀ s b a, φ 0 s b a = 0

variable (F : Features S A B E)

def Represents (T : ℕ) (θ : E) : Prop :=
  ∀ h, h ≤ T → ∀ s b a, ⟪F.φ h s b a, θ⟫ = Q D P h s b a

/-- The observable coefficient in a Bellman equation. h counts
future turns after this row. -/
def test (r : Row S A) (h : ℕ) (b : B) :=
  F.φ (h+1) r.state b r.act - later P (F.φ h) h b r

theorem eval_later (θ : E) (r : Row S A) (h : ℕ) (b : B) :
    ⟪later P (F.φ h) h b r, θ⟫ =
      later P (fun s m a => ⟪F.φ h s m a, θ⟫) h b r := by
  simp [later, sum_inner, real_inner_smul_left]

theorem exact_row {r : Row S A} (hr : D.Lived r) {T : ℕ} {θ : E}
    (hq : Represents D P F T θ) {h : ℕ} (ht : h < T) (b : B) :
    ⟪test P F r h b, θ⟫ = r.pay := by
  rw [test, inner_sub_left, eval_later, hq (h+1) ht, one_row D P hr]
  simp_rw [hq h ht.le]
  ring

/-- All the local equations together with the terminal anchor uniquely
fix the value function, even if they do not uniquely fix the weights. -/
theorem represents_iff (T : ℕ) (θ : E) :
    Represents D P F T θ ↔
      ∀ r, D.Lived r → ∀ h, h < T → ∀ b, ⟪test P F r h b, θ⟫ = r.pay := by
  refine ⟨fun hq r hr h ht b => exact_row D P F hr hq ht b, ?_⟩
  intro hr h
  induction h with
  | zero => intro _ s b a; simp [F.terminal, Q]
  | succ h ih =>
    intro ht s b a
    have hb := hr (D.row s a) (D.real s a) h ht b
    rw [test, inner_sub_left, eval_later] at hb
    simp_rw [ih (Nat.le_of_succ_le ht)] at hb
    rw [Q]
    exact (sub_eq_iff_eq_add.mp hb)

structure Lesson (S A B : Type*) where
  row : Row S A
  left : ℕ
  before : B

/-- One record may occur in many lessons with different clocks or
memories. No independence of these equations is required. -/
def design {I : Type*} (tape : I → Lesson S A B) (i : I) :=
  test P F (tape i).row (tape i).left (tape i).before

def labels {I : Type*} (tape : I → Lesson S A B) (i : I) := (tape i).row.pay

variable {I : Type*} (tape : I → Lesson S A B)

theorem fits_record {T : ℕ} {θ : E} (hq : Represents D P F T θ)
    (ht : ∀ i, D.Lived (tape i).row ∧ (tape i).left < T) :
    Fits (design P F tape) (labels tape) θ :=
  fun i => exact_row D P F (ht i).1 hq (ht i).2 _

variable [FiniteDimensional ℝ E]

/-- The sharp one-sided bound over the linear fits applies to the
real difference between a named alternative and a supplied act. -/
theorem act_loss {T : ℕ} {θ : E} {R : ℝ} (hq : Represents D P F T θ)
    (ht : ∀ i, D.Lived (tape i).row ∧ (tape i).left < T) (hr : ‖θ‖ ≤ R)
    {h : ℕ} (hn : h ≤ T) (s : S) (b : B) (a alt : A) :
    let L := rows (design P F tape)
    let c := F.φ h s b alt - F.φ h s b a
    let m := L.starProjection θ
    max 0 (Q D P h s b alt - Q D P h s b a) ≤ max 0 (⟪c,m⟫ + width L m c R) := by
  intro L c m
  have hf := fits_record D P F tape hq ht
  apply (shortfall hf hr c).2
  refine ⟨θ, hf, hr, ?_⟩
  rw [show c = F.φ h s b alt - F.φ h s b a from rfl, inner_sub_left, hq _ hn, hq _ hn]

section Path

/-- Time runs from T down to zero. Row j has j further turns after it.
The reference memory is updated with the supplied acts, including acts
different from those the reference would have taken. -/
structure Path (S A B : Type*) where
  state : ℕ → S
  memory : ℕ → B
  row : ℕ → Row S A

variable (path : Path S A B)

def Linked (T : ℕ) := ∀ j < T,
  (path.row j).state = path.state (j+1) ∧
  (path.row j).land = path.state j ∧
  P.write (j+1) (path.memory (j+1)) (path.row j) = path.memory j

def stepFeature (j : ℕ) :=
  test P F (path.row j) j (path.memory (j+1))

def startFeature (j : ℕ) :=
  ∑ l, P.prob j (path.state j) (path.memory j) l •
    F.φ j (path.state j) (path.memory j) (P.act j (path.state j) (path.memory j) l)

def comparison (j : ℕ) := startFeature P F path (j+1) -
  F.φ (j+1) (path.state (j+1)) (path.memory (j+1)) (path.row j).act

def reference (j : ℕ) :=
  ∑ l, P.prob j (path.state j) (path.memory j) l *
    Q D P j (path.state j) (path.memory j) (P.act j (path.state j) (path.memory j) l)

open Finset

omit [FiniteDimensional ℝ E] in
theorem telescope {T : ℕ} (h : Linked P path T) :
    (∑ j ∈ range T, comparison P F path j) + (∑ j ∈ range T, stepFeature P F path j) =
    startFeature P F path T := by
  have he (j : ℕ) (hj : j ∈ range T) : comparison P F path j + stepFeature P F path j =
      startFeature P F path (j+1) - startFeature P F path j := by
    obtain ⟨hs,hl,hb⟩ := h j (mem_range.mp hj)
    simp only [comparison, stepFeature, test, later, hs, hl, hb, startFeature]
    abel
  rw [← sum_add_distrib, sum_congr rfl he, sum_range_sub]
  simp [startFeature, F.terminal]

omit [FiniteDimensional ℝ E] in
theorem gap {T : ℕ} {θ : E} (hq : Represents D P F T θ)
    (hl : Linked P path T) (ht : ∀ j < T, D.Lived (path.row j)) :
    ⟪∑ j ∈ range T, comparison P F path j, θ⟫ =
      reference D P path T - ∑ j ∈ range T, (path.row j).pay := by
  have he (j : ℕ) (hj : j ∈ range T) :
      ⟪stepFeature P F path j, θ⟫ = (path.row j).pay :=
    exact_row D P F (ht j (mem_range.mp hj)) hq (mem_range.mp hj) _
  have hs : ⟪startFeature P F path T, θ⟫ = reference D P path T := by
    simp only [startFeature, sum_inner, real_inner_smul_left, hq _ le_rfl, reference]
  have hh := congrArg (fun v : E => ⟪v,θ⟫) (telescope P F path hl)
  have he' : ⟪∑ j ∈ range T, stepFeature P F path j, θ⟫ = ∑ j ∈ range T, (path.row j).pay := by
    rw [sum_inner, sum_congr rfl he]
  rw [inner_add_left, hs, he'] at hh
  exact eq_sub_of_add_eq hh

/-- The unknown part of the sum of *signed* contrasts equals that of
the reference's initial feature. All intervening terms are in the span
of the observed rows. The result does not bound a sum of absolute gaps. -/
theorem gap_residual {T : ℕ} (hl : Linked P path T) {L : Submodule ℝ E}
    (hm : ∀ j < T, stepFeature P F path j ∈ L) :
    residual L (∑ j ∈ range T, comparison P F path j) = residual L (startFeature P F path T) := by
  have hs : (∑ j ∈ range T, stepFeature P F path j) ∈ L :=
    L.sum_mem fun j hj => hm j (mem_range.mp hj)
  rw [← telescope P F path hl, NoiselessRead.residual, NoiselessRead.residual, map_add,
    Submodule.starProjection_eq_self_iff.mpr hs]
  abel

theorem life_bound {T : ℕ} {θ : E} {R : ℝ} (hq : Represents D P F T θ)
    (hl : Linked P path T) (ht : ∀ j < T, D.Lived (path.row j)) (hr : ‖θ‖ ≤ R)
    {L : Submodule ℝ E} (hm : ∀ j < T, stepFeature P F path j ∈ L) :
    |(reference D P path T - ∑ j ∈ range T, (path.row j).pay) -
      ⟪∑ j ∈ range T, comparison P F path j, L.starProjection θ⟫| ≤
    width L (L.starProjection θ) (startFeature P F path T) R := by
  rw [← gap D P F path hq hl ht, width, ← gap_residual P F path hl hm]
  exact read_bound rfl hr _

end Path

end
end ProgramRows

#print axioms ProgramRows.one_row
#print axioms ProgramRows.det_row
#print axioms ProgramRows.det_life
#print axioms ProgramRows.exact_row
#print axioms ProgramRows.represents_iff
#print axioms ProgramRows.fits_record
#print axioms ProgramRows.act_loss
#print axioms ProgramRows.telescope
#print axioms ProgramRows.gap
#print axioms ProgramRows.gap_residual
#print axioms ProgramRows.life_bound
