import OneLife

/-! Red-team checks on `OneLife.lean`. -/
open Finset
namespace OneLife
variable {W H A ι : Type*} [Fintype A] [Nonempty A]
variable {ρ : ι → ℝ} {q : ι → H → A → ℝ} {rew : W → H → A → ℝ} {nxt : W → H → A → H} {ε ω S : ℝ} {w : W} {i₀ : ι}

/-- The assumed `i₀` already IS a solution: its fixed greedy rule, with no learning, is within `2 n ε + 2 S` of every policy. -/
theorem greedy_ge (ht : Describes ρ q rew nxt ε i₀ w) (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S) :
    ∀ n l h, n * (ρ i₀ - ε) + top (q i₀) h - S ≤ life rew nxt w (fun _ => greedy (q i₀)) n l h
  | 0, l, h => by have := (top_mem (hS i₀) h).2; simp only [life]; push_cast; linarith
  | n + 1, l, h => by
    have ih := greedy_ge ht hS n (exper rew nxt w h (greedy (q i₀) h) :: l) (nxt w h (greedy (q i₀) h))
    have h1 := (abs_le.mp (ht h (greedy (q i₀) h))).2
    simp only [err, exper, q_greedy] at h1
    simp only [life]; push_cast; linarith

theorem class_contains_answer (ht : Describes ρ q rew nxt ε i₀ w) (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S)
    (π : List (Exp H A) → H → A) (n : ℕ) (h : H) :
    life rew nxt w π n [] h - life rew nxt w (fun _ => greedy (q i₀)) n [] h ≤ 2 * n * ε + S := by
  have := life_le ht hS π n [] h
  have := greedy_ge ht hS n [] h
  linarith

/-- With `ε ≤ ω`, each surprise eliminates a hypothesis: `d ≤ |ι|` with no structure at all. -/
theorem surpriseDim_card [Fintype ι] (hεω : ε ≤ ω) : SurpriseDim ρ q rew nxt ε ω w (Fintype.card ι) := by
  classical
  have key : ∀ D, Surprising ρ q rew nxt ε ω w D →
      D.length + (univ.filter fun i => Fits ρ q ε i D).card ≤ Fintype.card ι := by
    intro D
    induction D with
    | nil => intro _; simpa using card_le_univ (univ.filter fun i => Fits ρ q ε i [])
    | cons x D ih =>
      rintro ⟨hD, -, i, hf, hv⟩
      have h1 := ih hD
      have : (univ.filter fun i => Fits ρ q ε i (x :: D)).card < (univ.filter fun i => Fits ρ q ε i D).card := by
        refine card_lt_card ⟨fun j hj => ?_, fun hs => ?_⟩
        · simp only [mem_filter, mem_univ, true_and] at hj ⊢
          exact fun y hy => hj y (List.mem_cons_of_mem _ hy)
        · have := hs (by simpa using hf : i ∈ univ.filter fun i => Fits ρ q ε i D)
          simp only [mem_filter, mem_univ, true_and] at this
          linarith [this x List.mem_cons_self]
      rw [List.length_cons]; omega
  exact fun D hD => by have := key D hD; omega

/-- "Errors linear in features" is free for any finite class: use the errors themselves as `|ι|` features. -/
theorem linear_is_free [Fintype ι] [DecidableEq ι] (i : ι) (x : Exp H A) :
    err ρ q i x = (Pi.single i (1 : ℝ) : ι → ℝ) ⬝ᵥ (fun j => err ρ q j x) := by simp
end OneLife
#print axioms OneLife.class_contains_answer
#print axioms OneLife.surpriseDim_card
#print axioms OneLife.linear_is_free
