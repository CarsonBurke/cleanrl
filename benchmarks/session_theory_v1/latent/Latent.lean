import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# What must a memory contain to act near-optimally in a Bayes-adaptive problem?

Everything is stated per step on histories. No linearity, determinism or feature dimension is assumed.
`H` is any type of histories (state, episode clock and memory included), `step` appends an action and an observation.
-/

open Finset

set_option linter.unusedSectionVars false

namespace Latent

variable {H A O : Type*} [Fintype A] [Nonempty A] [Fintype O]

/-- Expected total reward over `n` more steps. The policy may use the whole history and the time left. -/
noncomputable def val (r : H → A → ℝ) (P : H → A → O → ℝ) (step : H → A → O → H) (π : ℕ → H → A) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => r h (π (n + 1) h) + ∑ o, P h (π (n + 1) h) o * val r P step π n (step h (π (n + 1) h) o)

/-- The optimum over all history-dependent behavior. -/
noncomputable def opt (r : H → A → ℝ) (P : H → A → O → ℝ) (step : H → A → O → H) : ℕ → H → ℝ
  | 0, _ => 0
  | n + 1, h => univ.sup' univ_nonempty fun a => r h a + ∑ o, P h a o * opt r P step n (step h a o)

/-- `P` is a probability of the next observation. -/
def IsProb (P : H → A → O → ℝ) : Prop := (∀ h a o, 0 ≤ P h a o) ∧ ∀ h a, ∑ o, P h a o = 1

section Process
variable {r : H → A → ℝ} {P : H → A → O → ℝ} {step : H → A → O → H}

theorem val_le_opt (hP : IsProb P) (π : ℕ → H → A) : ∀ n h, val r P step π n h ≤ opt r P step n h
  | 0, _ => le_rfl
  | n + 1, h => by
    refine le_trans ?_ (le_sup' (fun a => r h a + ∑ o, P h a o * opt r P step n (step h a o)) (mem_univ (π (n + 1) h)))
    simp only [val]
    gcongr with o
    · exact hP.1 _ _ _
    · exact val_le_opt hP π n _

/-- The optimum is attained by a history-dependent policy, so `opt` is not an unreachable bound. -/
theorem opt_attained : ∃ π : ℕ → H → A, ∀ n h, val r P step π n h = opt r P step n h := by
  classical
  have key : ∀ n h, ∃ a, opt r P step (n + 1) h = r h a + ∑ o, P h a o * opt r P step n (step h a o) := fun n h => by
    obtain ⟨a, _, ha⟩ := exists_mem_eq_sup' univ_nonempty fun a => r h a + ∑ o, P h a o * opt r P step n (step h a o)
    exact ⟨a, ha⟩
  choose f hf using key
  refine ⟨fun n h => f (n - 1) h, fun n => ?_⟩
  induction n with
  | zero => intro h; rfl
  | succ n ih => intro h; simp only [val, Nat.add_sub_cancel, ih]; exact (hf n h).symm

/-! ## 1. A certificate paid only along the agent's own stream -/

/-- Expected sum of the one-step errors `V̂(now) - reward - V̂(next)` met while actually following `π`. -/
noncomputable def tdSum (r : H → A → ℝ) (P : H → A → O → ℝ) (step : H → A → O → H) (Vh : ℕ → H → ℝ)
    (π : ℕ → H → A) : ℕ → H → ℝ :=
  val (H := ℕ × H) (fun x a => Vh x.1 x.2 - r x.2 a - ∑ o, P x.2 a o * Vh (x.1 - 1) (step x.2 a o))
    (fun x a o => P x.2 a o) (fun x a o => (x.1 - 1, step x.2 a o)) (fun _ x => π x.1 x.2) |> fun f n h => f n (n, h)

/-- Any estimate differs from the policy's true value by exactly the errors met on the way. -/
theorem estimate_sub_val (Vh : ℕ → H → ℝ) (h0 : ∀ h, Vh 0 h = 0) (π : ℕ → H → A) :
    ∀ n h, Vh n h - val r P step π n h = tdSum r P step Vh π n h
  | 0, h => by simp [tdSum, val, h0]
  | n + 1, h => by
    have ih := fun h => estimate_sub_val Vh h0 π n h
    simp only [tdSum, val, Nat.add_sub_cancel] at ih ⊢
    simp only [← ih, mul_sub, sum_sub_distrib]
    ring

/-- If the estimate is not below the optimum AT THE START, the loss is at most the errors met on the agent's own path. -/
theorem loss_le_tdSum (Vh : ℕ → H → ℝ) (h0 : ∀ h, Vh 0 h = 0) (π : ℕ → H → A) (n : ℕ) (h : H)
    (hopt : opt r P step n h ≤ Vh n h) : opt r P step n h - val r P step π n h ≤ tdSum r P step Vh π n h := by
  rw [← estimate_sub_val Vh h0 π]; linarith

/-! ## 2. A recurrent memory that predicts one step ahead is enough -/

/-- Greedy action in the memory's own model. -/
noncomputable def greedy {Z : Type*} (rh : Z → A → ℝ) (Ph : Z → A → O → ℝ) (u : Z → A → O → Z) (n : ℕ) (z : Z) : A :=
  Classical.choose (exists_mem_eq_sup' (univ_nonempty (α := A)) fun a => rh z a + ∑ o, Ph z a o * opt rh Ph u (n - 1) (u z a o))

theorem greedy_spec {Z : Type*} (rh : Z → A → ℝ) (Ph : Z → A → O → ℝ) (u : Z → A → O → Z) (n : ℕ) (z : Z) :
    opt rh Ph u (n + 1) z = rh z (greedy rh Ph u (n + 1) z) +
      ∑ o, Ph z (greedy rh Ph u (n + 1) z) o * opt rh Ph u n (u z (greedy rh Ph u (n + 1) z) o) :=
  (Classical.choose_spec (exists_mem_eq_sup' (univ_nonempty (α := A))
    fun a => rh z a + ∑ o, Ph z a o * opt rh Ph u n (u z a o))).2

section Memory
variable {Z : Type*} {σ : H → Z} {rh : Z → A → ℝ} {Ph : Z → A → O → ℝ} {u : Z → A → O → Z} {ε δ B : ℝ}

/-- One backup in the true process and in the memory's model differ by at most the one-step errors. -/
theorem backup_close (hP : IsProb P) (hσ : ∀ h a o, σ (step h a o) = u (σ h) a o)
    (hr : ∀ h a, |r h a - rh (σ h) a| ≤ ε) (hPh : ∀ h a, ∑ o, |P h a o - Ph (σ h) a o| ≤ δ)
    {n : ℕ} (hB : ∀ z, |opt rh Ph u n z| ≤ B) {W : H → ℝ} {c : ℝ} (hW : ∀ h, |W h - opt rh Ph u n (σ h)| ≤ c) (h : H) (a : A) :
    |(r h a + ∑ o, P h a o * W (step h a o)) - (rh (σ h) a + ∑ o, Ph (σ h) a o * opt rh Ph u n (u (σ h) a o))|
      ≤ ε + δ * B + c := by
  have e : (r h a + ∑ o, P h a o * W (step h a o)) - (rh (σ h) a + ∑ o, Ph (σ h) a o * opt rh Ph u n (u (σ h) a o)) =
      (r h a - rh (σ h) a) + ∑ o, (P h a o - Ph (σ h) a o) * opt rh Ph u n (u (σ h) a o) +
        ∑ o, P h a o * (W (step h a o) - opt rh Ph u n (σ (step h a o))) := by
    simp only [hσ, sub_mul, mul_sub, sum_sub_distrib]; ring
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB (σ h))
  have h2 : |∑ o, (P h a o - Ph (σ h) a o) * opt rh Ph u n (u (σ h) a o)| ≤ δ * B := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun o _ => ?_).trans
      ((sum_mul univ (fun o => |P h a o - Ph (σ h) a o|) B).symm.le.trans (mul_le_mul_of_nonneg_right (hPh h a) hB0)))
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hB _) (abs_nonneg _)
  have h3 : |∑ o, P h a o * (W (step h a o) - opt rh Ph u n (σ (step h a o)))| ≤ c := by
    refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum (g := fun o => P h a o * c) fun o _ => ?_).trans ?_)
    · rw [abs_mul, abs_of_nonneg (hP.1 h a o)]; exact mul_le_mul_of_nonneg_left (hW _) (hP.1 h a o)
    · rw [← sum_mul, hP.2, one_mul]
  rw [e]
  exact (abs_add_three _ _ _).trans (add_le_add (add_le_add (hr h a) h2) h3)

theorem sup'_close (f g : A → ℝ) {c : ℝ} (h : ∀ a, |f a - g a| ≤ c) :
    |univ.sup' univ_nonempty f - univ.sup' univ_nonempty g| ≤ c := by
  rw [abs_sub_le_iff]
  constructor
  · rw [sub_le_iff_le_add]
    exact sup'_le _ _ fun a _ => by linarith [(abs_le.mp (h a)).2, le_sup' g (mem_univ a)]
  · rw [sub_le_iff_le_add]
    exact sup'_le _ _ fun a _ => by linarith [(abs_le.mp (h a)).1, le_sup' f (mem_univ a)]

theorem opt_close (hP : IsProb P) (hσ : ∀ h a o, σ (step h a o) = u (σ h) a o)
    (hr : ∀ h a, |r h a - rh (σ h) a| ≤ ε) (hPh : ∀ h a, ∑ o, |P h a o - Ph (σ h) a o| ≤ δ)
    (hB : ∀ n z, |opt rh Ph u n z| ≤ B) : ∀ n h, |opt r P step n h - opt rh Ph u n (σ h)| ≤ n * (ε + δ * B)
  | 0, h => by simp [opt]
  | n + 1, h => by
    refine (sup'_close _ _ fun a => backup_close hP hσ hr hPh (hB n) (opt_close hP hσ hr hPh hB n) h a).trans_eq ?_
    push_cast; ring

/-- Acting greedily in the memory's own model loses at most `2 (ε + δ B)` per step against the optimum over
all history-dependent policies. Known as the approximate information state bound (Subramanian and Mahajan).
Its errors are uniform over ALL histories, including ones never visited: that assumption hides exploration. -/
theorem memory_near_optimal (hP : IsProb P) (hσ : ∀ h a o, σ (step h a o) = u (σ h) a o)
    (hr : ∀ h a, |r h a - rh (σ h) a| ≤ ε) (hPh : ∀ h a, ∑ o, |P h a o - Ph (σ h) a o| ≤ δ)
    (hB : ∀ n z, |opt rh Ph u n z| ≤ B) (n : ℕ) (h : H) :
    opt r P step n h - val r P step (fun n h => greedy rh Ph u n (σ h)) n h ≤ 2 * n * (ε + δ * B) := by
  have hv : ∀ n h, |val r P step (fun n h => greedy rh Ph u n (σ h)) n h - opt rh Ph u n (σ h)| ≤ n * (ε + δ * B) := by
    intro n
    induction n with
    | zero => intro h; simp [opt, val]
    | succ n ih =>
      intro h
      rw [greedy_spec]
      refine (backup_close hP hσ hr hPh (hB n) ih h _).trans_eq ?_
      push_cast; ring
  linarith [(abs_le.mp (opt_close hP hσ hr hPh hB n h)).2, (abs_le.mp (hv n h)).1]

end Memory
end Process

/-! ## 3. The Bayes-adaptive problem is such a process -/

section Bayes
variable {Ω : Type*} [Fintype Ω] [Nonempty O]

/-- Append to the history and reweight the worlds by how well they predicted the observation. -/
def bstep (step : H → A → O → H) (lik : Ω → H → A → O → ℝ) (x : H × (Ω → ℝ)) (a : A) (o : O) : H × (Ω → ℝ) :=
  (step x.1 a o, fun w => x.2 w * lik w x.1 a o)

/-- Posterior mean reward. -/
noncomputable def mixR (r : Ω → H → A → ℝ) (x : H × (Ω → ℝ)) (a : A) : ℝ := (∑ w, x.2 w * r w x.1 a) / ∑ w, x.2 w

/-- Posterior predictive probability; an arbitrary point mass after impossible histories. -/
noncomputable def mixP (lik : Ω → H → A → O → ℝ) (x : H × (Ω → ℝ)) (a : A) (o : O) : ℝ := by
  classical exact if ∑ w, x.2 w = 0 then (if o = Classical.arbitrary O then 1 else 0)
    else (∑ w, x.2 w * lik w x.1 a o) / ∑ w, x.2 w

/-- Value in one fixed world `w`; the policy sees the history and hence the posterior, never `w`. -/
noncomputable def worldVal (r : Ω → H → A → ℝ) (lik : Ω → H → A → O → ℝ) (step : H → A → O → H)
    (π : ℕ → H × (Ω → ℝ) → A) (w : Ω) : ℕ → H × (Ω → ℝ) → ℝ :=
  val (fun x a => r w x.1 a) (fun x a o => lik w x.1 a o) (bstep step lik) π

variable {r : Ω → H → A → ℝ} {lik : Ω → H → A → O → ℝ} {step : H → A → O → H}

/-- Running the posterior-predictive process is the same as drawing a world from the prior and living in it. -/
theorem bayes_value (π : ℕ → H × (Ω → ℝ) → A) : ∀ n h (b : Ω → ℝ), (∀ w, 0 ≤ b w) → (∀ w h a o, 0 ≤ lik w h a o) →
    (∑ w, b w) * val (mixR r) (mixP lik) (bstep step lik) π n (h, b) = ∑ w, b w * worldVal r lik step π w n (h, b)
  | 0, h, b, _, _ => by simp [val, worldVal]
  | n + 1, h, b, hb, hl => by
    by_cases hS : ∑ w, b w = 0
    · have : ∀ w, b w = 0 := fun w => (sum_eq_zero_iff_of_nonneg fun w _ => hb w).mp hS w (mem_univ w)
      simp [this]
    · set a := π (n + 1) (h, b) with ha
      have ih := fun o => bayes_value π n (step h a o) (fun w => b w * lik w h a o)
        (fun w => mul_nonneg (hb w) (hl w h a o)) hl
      have hP : ∀ o, (∑ w, b w) * mixP lik (h, b) a o = ∑ w, b w * lik w h a o := fun o => by
        simp only [mixP, hS, ite_false]; field_simp
      have hR : (∑ w, b w) * mixR r (h, b) a = ∑ w, b w * r w h a := by simp only [mixR]; field_simp
      calc _ = (∑ w, b w) * mixR r (h, b) a + ∑ o, ((∑ w, b w) * mixP lik (h, b) a o) *
              val (mixR r) (mixP lik) (bstep step lik) π n (step h a o, fun w => b w * lik w h a o) := by
            simp only [val, ← ha, mul_add, mul_sum, mul_assoc]; rfl
        _ = ∑ w, b w * r w h a + ∑ o, ∑ w, b w * lik w h a o *
              worldVal r lik step π w n (step h a o, fun w => b w * lik w h a o) := by
            simp only [hR, hP, ih]
        _ = _ := by
            rw [sum_comm, ← sum_add_distrib]
            refine sum_congr rfl fun w _ => ?_
            simp only [worldVal, val, ← ha, mul_add, mul_sum, mul_assoc]; rfl

theorem mixP_isProb (hl : ∀ w, IsProb (lik w)) :
    ∀ x : H × (Ω → ℝ), (∀ w, 0 ≤ x.2 w) → ∀ a, (∀ o, 0 ≤ mixP lik x a o) ∧ ∑ o, mixP lik x a o = 1 := by
  classical
  intro x hx a
  by_cases hS : ∑ w, x.2 w = 0
  · refine ⟨fun o => ?_, ?_⟩
    · simp only [mixP, hS, ite_true]; split_ifs <;> norm_num
    · simp [mixP, hS]
  · refine ⟨fun o => ?_, ?_⟩
    · simp only [mixP, hS, ite_false]
      exact div_nonneg (sum_nonneg fun w _ => mul_nonneg (hx w) ((hl w).1 _ _ _)) (sum_nonneg fun w _ => hx w)
    · simp only [mixP, hS, ite_false]
      rw [← sum_div, sum_comm]
      simp only [← mul_sum, (hl _).2, mul_one]
      exact div_self hS

/-- BOOKKEEPING, not a guarantee: a telescoping identity plus an ASSUMED optimistic start. It says where loss must show up,
not that it is small, and it does not use that `lik` is a probability. `V*` is the Bayes-adaptive optimum for prior `p`.
For ANY estimate `V̂` that is not below `V*` at the start of
the lifetime, and ANY policy, the Bayes loss is at most the one-step errors `V̂ - reward - V̂(next)` that the
agent actually meets in the world it is in, averaged over the prior. -/
theorem bayes_loss_le_own_errors (p : Ω → ℝ) (h1 : ∑ w, p w = 1)
    (Vh : ℕ → H × (Ω → ℝ) → ℝ) (h0 : ∀ x, Vh 0 x = 0) (π : ℕ → H × (Ω → ℝ) → A) (n : ℕ) (h : H)
    (hopt : opt (mixR r) (mixP lik) (bstep step lik) n (h, p) ≤ Vh n (h, p)) :
    opt (mixR r) (mixP lik) (bstep step lik) n (h, p) - ∑ w, p w * worldVal r lik step π w n (h, p) ≤
      ∑ w, p w * tdSum (fun x a => r w x.1 a) (fun x a o => lik w x.1 a o) (bstep step lik) Vh π n (h, p) := by
  have e : ∀ w, tdSum (fun x a => r w x.1 a) (fun x a o => lik w x.1 a o) (bstep step lik) Vh π n (h, p) =
      Vh n (h, p) - worldVal r lik step π w n (h, p) := fun w => (estimate_sub_val Vh h0 π n (h, p)).symm
  simp only [e, mul_sub, sum_sub_distrib, ← sum_mul, h1, one_mul]
  linarith

end Bayes

/-! ## 4. What is not enough -/

/-- Knowing `V*` exactly does not tell you how to act: two one-step worlds with the same `V*`, where every action
loses at least 1 in one of them. Knowing `Q*` exactly does: act greedily. -/
theorem optimal_V_does_not_determine_action :
    ∃ q : Bool → Bool → ℝ, (∀ w w', univ.sup' univ_nonempty (q w) = univ.sup' univ_nonempty (q w')) ∧
      ∀ a, ∃ w, q w a + 1 ≤ univ.sup' univ_nonempty (q w) := by
  refine ⟨fun w a => if w = a then 1 else 0, ?_, fun a => ⟨!a, ?_⟩⟩
  · have : ∀ w : Bool, univ.sup' univ_nonempty (fun a => if w = a then (1 : ℝ) else 0) = 1 := fun w =>
      le_antisymm (sup'_le _ _ fun a _ => by split_ifs <;> norm_num)
        (by simpa using le_sup' (fun a => if w = a then (1 : ℝ) else 0) (mem_univ w))
    intro w w'; rw [this, this]
  · have := le_sup' (fun x => if (!a) = x then (1 : ℝ) else 0) (mem_univ (!a))
    cases a <;> simpa using this

end Latent
#print axioms Latent.opt_attained
#print axioms Latent.val_le_opt
#print axioms Latent.memory_near_optimal
#print axioms Latent.bayes_value
#print axioms Latent.bayes_loss_le_own_errors
#print axioms Latent.optimal_V_does_not_determine_action
