import Mathlib.Algebra.BigOperators.Field
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.Tactic

/-!
# One life, one unknown world, no resets

A world is a deterministic reward and next-state map. The agent lives `n` steps in one of them and is never reset.
Each hypothesis `i` is a slow number `ρ i` (reward per step it promises) and a fast value `q i h a` (what an action is
worth relative to that rate). The agent acts greedily on the most promising hypothesis that its own surprises have
not contradicted. No model of the world and no lookahead: one maximum over actions, one over hypotheses.
A hypothesis must fit past surprises within `ε`; only an error above `ω` counts as a new surprise. With `ω = ε > 0`
surprises may never end (`Tolerance.lean`), so the two must differ.
-/

open Finset

namespace OneLife

variable {W H A ι : Type*} [Fintype A] [Nonempty A]

/-- One experienced transition: where, what, reward, where next. -/
abbrev Exp (H A : Type*) := (H × A) × (ℝ × H)

noncomputable def top (q : H → A → ℝ) (h : H) : ℝ := univ.sup' univ_nonempty (q h)

noncomputable def greedy (q : H → A → ℝ) (h : H) : A := Classical.choose (exists_mem_eq_sup' univ_nonempty (q h))

theorem le_top (q : H → A → ℝ) (h : H) (a : A) : q h a ≤ top q h := le_sup' (q h) (mem_univ a)

theorem q_greedy (q : H → A → ℝ) (h : H) : q h (greedy q h) = top q h :=
  (Classical.choose_spec (exists_mem_eq_sup' univ_nonempty (q h))).2.symm

theorem top_mem {q : H → A → ℝ} {S : ℝ} (hS : ∀ h a, 0 ≤ q h a ∧ q h a ≤ S) (h : H) : 0 ≤ top q h ∧ top q h ≤ S := by
  rw [← q_greedy q h]; exact hS h _

variable (ρ : ι → ℝ) (q : ι → H → A → ℝ)

/-- How far hypothesis `i` is off on one transition. Computable from the transition alone. -/
noncomputable def err (i : ι) (x : Exp H A) : ℝ := q i x.1.1 x.1.2 + ρ i - x.2.1 - top (q i) x.2.2

def Fits (ε : ℝ) (i : ι) (D : List (Exp H A)) : Prop := ∀ x ∈ D, |err ρ q i x| ≤ ε

open Classical in
/-- The most promising hypothesis that fits the surprises so far. -/
noncomputable def pick [Fintype ι] [Nonempty ι] (ε : ℝ) (D : List (Exp H A)) : ι :=
  if h : (univ.filter fun i => Fits ρ q ε i D).Nonempty then Classical.choose (exists_max_image _ ρ h)
  else Classical.arbitrary ι

open Classical in
/-- Memory: only the transitions that contradicted the hypothesis in use. -/
noncomputable def mem [Fintype ι] [Nonempty ι] (ε ω : ℝ) : List (Exp H A) → List (Exp H A)
  | [] => []
  | x :: l => if ω < |err ρ q (pick ρ q ε (mem ε ω l)) x| then x :: mem ε ω l else mem ε ω l

/-- THE AGENT: a function of its own past and the current state, the same in every world. -/
noncomputable def agent [Fintype ι] [Nonempty ι] (ε ω : ℝ) (l : List (Exp H A)) (h : H) : A :=
  greedy (q (pick ρ q ε (mem ρ q ε ω l))) h

variable (rew : W → H → A → ℝ) (nxt : W → H → A → H)

def exper (w : W) (h : H) (a : A) : Exp H A := ((h, a), (rew w h a, nxt w h a))

/-- Total reward over `n` further steps of one uninterrupted life in world `w`, for ANY history-dependent policy. -/
noncomputable def life (w : W) (π : List (Exp H A) → H → A) : ℕ → List (Exp H A) → H → ℝ
  | 0, _, _ => 0
  | n + 1, l, h => rew w h (π l h) + life w π n (exper rew nxt w h (π l h) :: l) (nxt w h (π l h))

/-- `D` could be a list of surprises in world `w`: each transition contradicted a hypothesis that fitted the earlier ones. -/
def Surprising (ε ω : ℝ) (w : W) : List (Exp H A) → Prop
  | [] => True
  | x :: D => Surprising ε ω w D ∧ (∃ h a, x = exper rew nxt w h a) ∧ ∃ i, Fits ρ q ε i D ∧ ω < |err ρ q i x|

/-- How much there is to learn in world `w`: no list of surprises is longer than `d`. -/
def SurpriseDim (ε ω : ℝ) (w : W) (d : ℕ) : Prop := ∀ D, Surprising ρ q rew nxt ε ω w D → D.length ≤ d

/-- Hypothesis `i` describes world `w` up to `ε`. -/
def Describes (ε : ℝ) (i : ι) (w : W) : Prop := ∀ h a, |err ρ q i (exper rew nxt w h a)| ≤ ε

variable {ρ q rew nxt} {ε ω S M : ℝ} {w : W} {i₀ : ι} {d : ℕ}

theorem fits_of_describes (ht : Describes ρ q rew nxt ε i₀ w) :
    ∀ D, Surprising ρ q rew nxt ε ω w D → Fits ρ q ε i₀ D
  | [], _ => by simp [Fits]
  | x :: D, ⟨hD, ⟨h, a, hx⟩, _⟩ => by
    intro y hy
    rcases List.mem_cons.mp hy with rfl | hy
    · rw [hx]; exact ht h a
    · exact fits_of_describes ht D hD y hy

/-- Optimism is a consequence, not an assumption: the true description is never ruled out. -/
theorem pick_spec [Fintype ι] [Nonempty ι] {D : List (Exp H A)} (h0 : Fits ρ q ε i₀ D) :
    Fits ρ q ε (pick ρ q ε D) D ∧ ρ i₀ ≤ ρ (pick ρ q ε D) := by
  classical
  have hne : (univ.filter fun i => Fits ρ q ε i D).Nonempty := ⟨i₀, by simpa using h0⟩
  have hs := Classical.choose_spec (exists_max_image _ ρ hne)
  rw [pick, dite_eq_left hne]
  exact ⟨by simpa using hs.1, hs.2 i₀ (by simpa using h0)⟩

/-- No policy whatsoever earns more than the promised rate of a correct description, up to `ε` per step and `S` once. -/
theorem life_le (ht : Describes ρ q rew nxt ε i₀ w) (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S)
    (π : List (Exp H A) → H → A) : ∀ n l h, life rew nxt w π n l h ≤ n * (ρ i₀ + ε) + top (q i₀) h
  | 0, l, h => by
    simpa [life] using (top_mem (hS i₀) h).1
  | n + 1, l, h => by
    have ih := life_le ht hS π n (exper rew nxt w h (π l h) :: l) (nxt w h (π l h))
    have h1 := (abs_le.mp (ht h (π l h))).1
    have h2 := le_top (q i₀) h (π l h)
    simp only [err, exper] at h1
    simp only [life]; push_cast; linarith

theorem agent_ge [Fintype ι] [Nonempty ι] (ht : Describes ρ q rew nxt ε i₀ w) (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S)
    (hM : ∀ h a, ρ i₀ - rew w h a ≤ M) (hC : 0 ≤ S + M) (hω : 0 ≤ ω) (hd : SurpriseDim ρ q rew nxt ε ω w d) :
    ∀ n l h, Surprising ρ q rew nxt ε ω w (mem ρ q ε ω l) →
      n * (ρ i₀ - ω) + top (q (pick ρ q ε (mem ρ q ε ω l))) h - (d - (mem ρ q ε ω l).length) * (S + M) - S ≤
        life rew nxt w (agent ρ q ε ω) n l h := by
  classical
  intro n
  induction n with
  | zero =>
    intro l h hl
    have h1 := (top_mem (hS (pick ρ q ε (mem ρ q ε ω l))) h).2
    have h2 : ((mem ρ q ε ω l).length : ℝ) ≤ d := by exact_mod_cast hd _ hl
    have h3 := mul_nonneg (sub_nonneg.mpr h2) hC
    simp only [life]; push_cast; linarith
  | succ n ih =>
    intro l h hl
    set D := mem ρ q ε ω l with hD
    set i := pick ρ q ε D with hi
    set a := greedy (q i) h with ha
    set x := exper rew nxt w h a with hx
    have hact : agent ρ q ε ω l h = a := rfl
    have hp := pick_spec (fits_of_describes ht D hl)
    have hq : q i h a = top (q i) h := q_greedy _ _
    have he : err ρ q i x = top (q i) h + ρ i - rew w h a - top (q i) (nxt w h a) := by rw [← hq]; rfl
    by_cases hv : ω < |err ρ q i x|
    · have hm : mem ρ q ε ω (x :: l) = x :: D := by simp only [mem, ← hD, ← hi, hv, ite_true]
      have hs : Surprising ρ q rew nxt ε ω w (x :: D) := ⟨hl, ⟨h, a, rfl⟩, i, hp.1, hv⟩
      have := ih (x :: l) (nxt w h a) (by rw [hm]; exact hs)
      rw [hm, List.length_cons] at this
      have h1 := (top_mem (hS i) h).2
      have h2 := (top_mem (hS (pick ρ q ε (x :: D))) (nxt w h a)).1
      have h3 := hM h a
      simp only [life, hact]; push_cast at this ⊢
      linarith
    · have hm : mem ρ q ε ω (x :: l) = D := by simp only [mem, ← hD, ← hi, hv, ite_false]
      have := ih (x :: l) (nxt w h a) (by rw [hm]; exact hl)
      rw [hm] at this
      have h1 := (abs_le.mp (not_lt.mp hv)).2
      rw [he] at h1
      have h2 := hp.2
      simp only [life, hact]; push_cast
      linarith

/-- MAIN. One life, no resets. For every prior `p` over worlds and EVERY history-dependent policy `π`, hence for the
Bayes-adaptive optimum, the agent's expected total reward over `n` steps is within
`n (ε + ω) + d (S + M) + 2 S`. -/
theorem near_bayes_optimal [Fintype W] [Fintype ι] [Nonempty ι] (t : W → ι)
    (ht : ∀ w, Describes ρ q rew nxt ε (t w) w) (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S)
    (hM : ∀ w h a, ρ (t w) - rew w h a ≤ M) (hC : 0 ≤ S + M) (hω : 0 ≤ ω) (hd : ∀ w, SurpriseDim ρ q rew nxt ε ω w d)
    (p : W → ℝ) (hp : ∀ w, 0 ≤ p w) (h1 : ∑ w, p w = 1) (π : List (Exp H A) → H → A) (n : ℕ) (h : H) :
    ∑ w, p w * life rew nxt w π n [] h - ∑ w, p w * life rew nxt w (agent ρ q ε ω) n [] h ≤
      n * (ε + ω) + d * (S + M) + 2 * S := by
  rw [← sum_sub_distrib]
  calc _ ≤ ∑ w, p w * (n * (ε + ω) + d * (S + M) + 2 * S) := by
        refine sum_le_sum fun w _ => ?_
        rw [← mul_sub]
        refine mul_le_mul_of_nonneg_left ?_ (hp w)
        have a1 := life_le (ht w) hS π n [] h
        have a2 := agent_ge (ht w) hS (hM w) hC hω (hd w) n [] h trivial
        have a3 := (top_mem (hS (t w)) h).2
        have a4 := (top_mem (hS (pick ρ q ε [])) h).1
        simp only [mem, List.length_nil, Nat.cast_zero, sub_zero] at a2
        linarith
    _ = _ := by rw [← sum_mul, h1, one_mul]

/-! ## How large is `d`? -/

/-- If errors are linear in `k` features of the transition and hypotheses fit exactly, there are at most `k` surprises,
however many states, actions, worlds and hypotheses there are and however long the life is. -/
theorem surpriseDim_linear {V : Type*} [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V] (ψ : Exp H A → V)
    (L : ι → V →ₗ[ℝ] ℝ) (hL : ∀ i h a, err ρ q i (exper rew nxt w h a) = L i (ψ (exper rew nxt w h a))) :
    SurpriseDim ρ q rew nxt 0 0 w (Module.finrank ℝ V) := by
  have key : ∀ D, Surprising ρ q rew nxt 0 0 w D →
      D.length ≤ Module.finrank ℝ (Submodule.span ℝ (ψ '' {x | x ∈ D})) ∧ ∀ x ∈ D, ∃ h a, x = exper rew nxt w h a := by
    intro D
    induction D with
    | nil => simp
    | cons x D ih =>
      rintro ⟨hD, ⟨h, a, hx⟩, i, hfit, hv⟩
      obtain ⟨h1, h2⟩ := ih hD
      refine ⟨?_, fun y hy => (List.mem_cons.mp hy).elim (fun e => ⟨h, a, e ▸ hx⟩) (h2 y)⟩
      have hker : Submodule.span ℝ (ψ '' {x | x ∈ D}) ≤ LinearMap.ker (L i) := by
        rw [Submodule.span_le]
        rintro _ ⟨y, hy, rfl⟩
        obtain ⟨h', a', rfl⟩ := h2 y hy
        have := abs_nonpos_iff.mp (hfit _ hy)
        rw [hL] at this; exact this
      have hnot : ψ x ∉ Submodule.span ℝ (ψ '' {x | x ∈ D}) := fun hm => by
        have h0 : L i (ψ x) = 0 := hker hm
        rw [hx, ← hL, ← hx] at h0
        simp [h0] at hv
      have hlt : Submodule.span ℝ (ψ '' {x | x ∈ D}) < Submodule.span ℝ (ψ '' {y | y ∈ x :: D}) :=
        lt_of_le_of_ne (Submodule.span_mono (Set.image_mono fun y hy => List.mem_cons_of_mem _ hy))
          fun e => hnot (e ▸ Submodule.subset_span ⟨x, List.mem_cons_self, rfl⟩)
      have := Submodule.finrank_lt_finrank_of_lt hlt
      rw [List.length_cons]; omega
  exact fun D hD => (key D hD).1.trans (Submodule.finrank_le _)

end OneLife

/-! ## The hypotheses can be met: `K` unknown worlds, one good action each -/

namespace Example
open OneLife

variable {K : ℕ}

def rw' (w : Fin K) (_ : Unit) (a : Fin K) : ℝ := if a = w then 1 else 0
def q' (i : Fin K) (_ : Unit) (a : Fin K) : ℝ := if a = i then 1 else 0

theorem top_q' [NeZero K] (i : Fin K) (h : Unit) : top (q' i) h = 1 :=
  le_antisymm (sup'_le _ _ fun a _ => by unfold q'; split_ifs <;> norm_num) (by simpa [q'] using le_top (q' i) h i)

theorem err' [NeZero K] (i w a : Fin K) :
    err (fun _ => 1) q' i (exper rw' (fun _ _ _ => ()) w () a) = (if a = i then 1 else 0) - if a = w then 1 else 0 := by
  simp only [err, exper, top_q', q', rw']
  rcases eq_or_ne a i with rfl | h1
  · rcases eq_or_ne a w with rfl | h2
    · simp
    · simp [h2]
  · rcases eq_or_ne a w with rfl | h2
    · simp [h1]
    · simp [h1, h2]

theorem dim' [NeZero K] (w : Fin K) : SurpriseDim (fun _ => 1) q' rw' (fun _ _ _ => ()) 0 0 w K := by
  have h := surpriseDim_linear (ρ := fun _ : Fin K => (1 : ℝ)) (q := q') (rew := rw') (nxt := fun _ _ _ => ()) (w := w)
    (V := Fin K → ℝ) (fun x => Pi.single x.1.2 1) (fun i => (LinearMap.proj i : (Fin K → ℝ) →ₗ[ℝ] ℝ) - (LinearMap.proj w : (Fin K → ℝ) →ₗ[ℝ] ℝ)) (fun i _ a => by
      rw [show exper rw' (fun _ _ _ => ()) w _ a = exper rw' (fun _ _ _ => ()) w () a from rfl, err']
      show _ = (Pi.single a (1 : ℝ) : Fin K → ℝ) i - (Pi.single a (1 : ℝ) : Fin K → ℝ) w
      by_cases h1 : a = i <;> by_cases h2 : a = w <;> simp [h1, h2, Pi.single_apply, eq_comm])
  simpa using h

theorem example_bound [NeZero K] (p : Fin K → ℝ) (hp : ∀ w, 0 ≤ p w) (h1 : ∑ w, p w = 1)
    (π : List (Exp Unit (Fin K)) → Unit → Fin K) (n : ℕ) :
    ∑ w, p w * life rw' (fun _ _ _ => ()) w π n [] () -
      ∑ w, p w * life rw' (fun _ _ _ => ()) w (agent (fun _ => 1) q' 0 0) n [] () ≤ 2 * K + 2 := by
  have := near_bayes_optimal (ρ := fun _ : Fin K => (1 : ℝ)) (q := q') (rew := rw') (nxt := fun _ _ _ => ()) (ε := 0)
    (ω := 0) (S := 1) (M := 1) (d := K) id (fun w h a => by
      show |err (fun _ => 1) q' w (exper rw' (fun _ _ _ => ()) w () a)| ≤ 0
      rw [err' w w a, sub_self, abs_zero])
    (fun i h a => by unfold q'; split_ifs <;> norm_num) (fun w h a => by unfold rw'; split_ifs <;> norm_num)
    (by norm_num) le_rfl dim' p hp h1 π n ()
  linarith

end Example
#print axioms OneLife.near_bayes_optimal
#print axioms OneLife.life_le
#print axioms OneLife.agent_ge
#print axioms OneLife.surpriseDim_linear
#print axioms Example.example_bound
