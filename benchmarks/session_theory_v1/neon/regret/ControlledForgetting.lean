import Mathlib.Tactic

/-!
# The lifetime cost of acting and forgetting

An experiment has a finite latent outcome ω, including all exogenous
randomness. The current physical state can depend on earlier commands.
A signal is an equivalence relation on outcomes. A
command can use that signal only. The fresh observation, and hence later
information, may depend on the command.

The value is the best *expected* remaining pay of a reader allowed to
retain everything from the given signal onwards. Its recursion ranges
over measurable acts, not over latent outcomes separately. All terms in
the bill refer to the actual state and information of a supplied course.
Remaining times count down, with transition i going from i+1 to i.

For a cue before acting, the pre-act signal includes the cue. Include
in see the revealed pay, landing and next cue whenever observable. If
the write precedes that next cue, the stored part of the successor may
use only the preceding inputs. The successor signal pairs that stored
part with the next cue. Private randomization for a command must be
available in its pre-act signal. Finite independent seeds can instead
be conditioned on outside this theorem.
-/

namespace ControlledForgetting
open Finset
open scoped Classical
noncomputable section

abbrev Signal (Ω : Type*) := Ω → Ω → Prop

variable {Ω X A O : Type*}

/-- Every pair that fine fails to separate is also merged by coarse. -/
def Refines (fine coarse : Signal Ω) := ∀ ω ω', fine ω ω' → coarse ω ω'

def Uses (s : Signal Ω) (a : Ω → A) := ∀ ω ω', s ω ω' → a ω = a ω'

/-- A deterministic write, including its known inputs, is a garbling. -/
theorem write_refines {U W : Type*} (u : Ω → U) (f : U → W) :
    Refines (fun i j => u i = u j) (fun i j => f (u i) = f (u j)) :=
  fun _ _ h => congrArg f h

theorem signal_equivalence {U : Type*} (u : Ω → U) :
    Equivalence (fun i j => u i = u j) :=
  ⟨fun _ => rfl, fun h => h.symm, fun h g => h.trans g⟩

variable [Fintype Ω] [Fintype A] [Nonempty A]

def choices (s : Signal Ω) (A : Type*) [Fintype A] :=
  univ.filter (fun a : Ω → A => Uses s a)

theorem has_choice (s : Signal Ω) : (choices s A).Nonempty := by
  obtain ⟨a⟩ := ‹Nonempty A›
  exact ⟨fun _ => a, mem_filter.mpr ⟨mem_univ _, fun _ _ _ => rfl⟩⟩

structure Body (Ω X A O : Type*) [Fintype Ω] where
  mass : Ω → ℝ
  nn : ∀ ω, 0 ≤ mass ω
  total : ∑ ω, mass ω = 1
  move : ℕ → Ω → X → A → X
  see : ℕ → Ω → X → A → O
  pay : ℕ → Ω → X → A → ℝ

namespace Body
variable (B : Body Ω X A O)

def next (i : ℕ) (x : Ω → X) (a : Ω → A) (ω : Ω) := B.move i ω (x ω) (a ω)

def full (i : ℕ) (x : Ω → X) (s : Signal Ω) (a : Ω → A) : Signal Ω :=
  fun ω ω' => s ω ω' ∧ a ω = a ω' ∧ B.see i ω (x ω) (a ω) = B.see i ω' (x ω') (a ω')

omit [Fintype A] [Nonempty A] in
theorem full_equivalence (i : ℕ) (x : Ω → X) {s : Signal Ω} (a : Ω → A)
    (hs : Equivalence s) : Equivalence (B.full i x s a) :=
  ⟨fun w => ⟨hs.refl w, rfl, rfl⟩,
   fun h => ⟨hs.symm h.1, h.2.1.symm, h.2.2.symm⟩,
   fun h g => ⟨hs.trans h.1 g.1, h.2.1.trans g.2.1, h.2.2.trans g.2.2⟩⟩

def earn (i : ℕ) (x : Ω → X) (a : Ω → A) :=
  ∑ ω, B.mass ω * B.pay i ω (x ω) (a ω)

def V : ℕ → (Ω → X) → Signal Ω → ℝ
  | 0, _, _ => 0
  | i+1, x, s => (choices s A).sup' (has_choice s)
      (fun a => B.earn i x a + V i (B.next i x a) (B.full i x s a))

def Q (i : ℕ) (x : Ω → X) (s : Signal Ω) (a : Ω → A) :=
  B.earn i x a + B.V i (B.next i x a) (B.full i x s a)

theorem Q_le (i : ℕ) (x : Ω → X) {s : Signal Ω} {a : Ω → A} (ha : Uses s a) :
    B.Q i x s a ≤ B.V (i+1) x s := by
  rw [V]
  exact le_sup' (f := B.Q i x s) (mem_filter.mpr ⟨mem_univ a, ha⟩)

/-- The same physical state and the same act give the same row under
either information partition. Only the retained distinction changes. -/
theorem monotone (i : ℕ) (x : Ω → X) {f c : Signal Ω} (h : Refines f c) :
    B.V i x c ≤ B.V i x f := by
  induction i generalizing x f c with
  | zero => simp [V]
  | succ i ih =>
    rw [V]
    apply sup'_le
    intro a ha
    have hac : Uses c a := (mem_filter.mp ha).2
    have haf : Uses f a := fun ω ω' e => hac ω ω' (h _ _ e)
    have hr : Refines (B.full i x f a) (B.full i x c a) :=
      fun ω ω' e => ⟨h ω ω' e.1, e.2⟩
    exact le_trans (add_le_add le_rfl (ih _ hr)) (B.Q_le i x haf)

/-- A supplied course. `keep` requires only that a write be a function
of the previous information, executed command and observation. -/
structure Course (T : ℕ) where
  x : ℕ → Ω → X
  w : ℕ → Signal Ω
  act : ℕ → Ω → A
  information : ∀ i ≤ T, Equivalence (w i)
  allowed : ∀ i < T, Uses (w (i+1)) (act i)
  land : ∀ i < T, x i = B.next i (x (i+1)) (act i)
  keep : ∀ i < T, Refines (B.full i (x (i+1)) (w (i+1)) (act i)) (w i)

namespace Course
variable {B} {T : ℕ} (L : B.Course T)

def worth (i : ℕ) := B.V i (L.x i) (L.w i)
def reward (i : ℕ) := B.earn i (L.x (i+1)) (L.act i)
def actionGap (i : ℕ) :=
  L.worth (i+1) - B.Q i (L.x (i+1)) (L.w (i+1)) (L.act i)
def writeGap (i : ℕ) :=
  B.V i (L.x i) (B.full i (L.x (i+1)) (L.w (i+1)) (L.act i)) - L.worth i

theorem action_nonneg {i : ℕ} (hi : i < T) : 0 ≤ L.actionGap i :=
  sub_nonneg.mpr (B.Q_le _ _ (L.allowed i hi))

theorem write_nonneg {i : ℕ} (hi : i < T) : 0 ≤ L.writeGap i :=
  sub_nonneg.mpr (B.monotone _ _ (L.keep i hi))

theorem one_step {i : ℕ} (hi : i < T) :
    L.worth (i+1) - L.worth i = L.reward i + L.actionGap i + L.writeGap i := by
  unfold actionGap writeGap Q reward
  rw [← L.land i hi]
  ring

/-- Both gaps are measured along the actual course, even when the
act changes what the next observation will reveal. -/
theorem lifetime :
    B.V T (L.x T) (L.w T) - (∑ i ∈ range T, L.reward i) =
      (∑ i ∈ range T, L.actionGap i) + ∑ i ∈ range T, L.writeGap i := by
  have he := sum_congr (s₁ := range T) rfl (fun i hi => L.one_step (mem_range.mp hi))
  rw [sum_range_sub, sum_add_distrib, sum_add_distrib] at he
  have hz : L.worth 0 = 0 := by simp [worth, V]
  change L.worth T - _ = _
  linarith

theorem exact_iff :
    B.V T (L.x T) (L.w T) = (∑ i ∈ range T, L.reward i) ↔
      (∀ i < T, L.actionGap i = 0) ∧ ∀ i < T, L.writeGap i = 0 := by
  rw [← sub_eq_zero, L.lifetime, add_eq_zero_iff_of_nonneg
    (sum_nonneg fun i hi => L.action_nonneg (mem_range.mp hi))
    (sum_nonneg fun i hi => L.write_nonneg (mem_range.mp hi)),
    sum_eq_zero_iff_of_nonneg (fun i hi => L.action_nonneg (mem_range.mp hi)),
    sum_eq_zero_iff_of_nonneg (fun i hi => L.write_nonneg (mem_range.mp hi))]
  simp

end Course
end Body
end
end ControlledForgetting

#print axioms ControlledForgetting.write_refines
#print axioms ControlledForgetting.Body.Q_le
#print axioms ControlledForgetting.Body.monotone
#print axioms ControlledForgetting.Body.Course.action_nonneg
#print axioms ControlledForgetting.Body.Course.write_nonneg
#print axioms ControlledForgetting.Body.Course.one_step
#print axioms ControlledForgetting.Body.Course.lifetime
#print axioms ControlledForgetting.Body.Course.exact_iff
#print axioms ControlledForgetting.Body.full_equivalence
