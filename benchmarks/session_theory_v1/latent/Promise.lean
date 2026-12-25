import OneLife
import MisspecifiedLinear

/-!
# Charging only for broken promises

`OneLife.lean` needs every single step predicted within `ε`. Real HalfCheetah data misses that by orders of magnitude.
Here a hypothesis is judged on whole stretches of life. Along a stretch lived by its own greedy actions the fast values
cancel, so its summed error is what it promised (rate times time) minus what was paid, up to the two end values.
Large errors that average out cost nothing.

The world may depend on the entire past and `w` may contain a random seed, so noise and an agent whose own learning
changes what it can do are both covered.
-/

open Finset Matrix

namespace Promise
open OneLife (Exp top greedy le_top q_greedy top_mem err)

variable {W H A ι : Type*} [Fintype A] [Nonempty A] (ρ : ι → ℝ) (q : ι → H → A → ℝ)

/-- Error of hypothesis `i` summed, WITH its sign, over a stretch of consecutive experience. -/
noncomputable def total (i : ι) (s : List (Exp H A)) : ℝ := (s.map (err ρ q i)).sum

/-- Allowed total error on a stretch: a constant for luck and end effects, plus an average error per step. -/
def tol (c ε : ℝ) (s : List (Exp H A)) : ℝ := c + ε * s.length

def Fits (c ε : ℝ) (i : ι) (D : List (List (Exp H A))) : Prop := ∀ s ∈ D, |total ρ q i s| ≤ tol c ε s

open Classical in
noncomputable def pick [Fintype ι] [Nonempty ι] (c ε : ℝ) (D : List (List (Exp H A))) : ι :=
  if h : (univ.filter fun i => Fits ρ q c ε i D).Nonempty then Classical.choose (exists_max_image _ ρ h)
  else Classical.arbitrary ι

open Classical in
/-- Memory: closed stretches, each of which broke the promise then in use, and the stretch being lived now. A stretch closes when
the shortfall passes `κ` times the tolerance. Being paid MORE than promised never closes one. -/
noncomputable def mem [Fintype ι] [Nonempty ι] (c ε κ : ℝ) : List (Exp H A) → List (List (Exp H A)) × List (Exp H A)
  | [] => ([], [])
  | x :: l =>
    let m := mem c ε κ l
    if κ * tol c ε (x :: m.2) < total ρ q (pick ρ q c ε m.1) (x :: m.2) then ((x :: m.2) :: m.1, []) else (m.1, x :: m.2)

noncomputable def agent [Fintype ι] [Nonempty ι] (c ε κ : ℝ) (l : List (Exp H A)) (h : H) : A :=
  greedy (q (pick ρ q c ε (mem ρ q c ε κ l).1)) h

variable (rew : W → List (Exp H A) → H → A → ℝ) (nxt : W → List (Exp H A) → H → A → H)

/-- One step in a world that may depend on the whole past `l`. -/
def exper (w : W) (l : List (Exp H A)) (h : H) (a : A) : Exp H A := ((h, a), (rew w l h a, nxt w l h a))

noncomputable def life (w : W) (π : List (Exp H A) → H → A) : ℕ → List (Exp H A) → H → ℝ
  | 0, _, _ => 0
  | n + 1, l, h => rew w l h (π l h) + life w π n (exper rew nxt w l h (π l h) :: l) (nxt w l h (π l h))

/-- `P` holds of every stretch this agent closes during its own next `n` steps. Nothing is asked of lives it does not live. -/
def Along [Fintype ι] [Nonempty ι] (c ε κ : ℝ) (P : List (Exp H A) → Prop) (w : W) : ℕ → List (Exp H A) → H → Prop
  | 0, l, _ => ∀ s ∈ (mem ρ q c ε κ l).1, P s
  | n + 1, l, h => (∀ s ∈ (mem ρ q c ε κ l).1, P s) ∧
      Along c ε κ P w n (exper rew nxt w l h (agent ρ q c ε κ l h) :: l) (nxt w l h (agent ρ q c ε κ l h))

/-- A possible list of broken promises: each stretch disappointed a hypothesis that explained all earlier ones. -/
def Broken (c ε κ : ℝ) (P : List (Exp H A) → Prop) : List (List (Exp H A)) → Prop
  | [] => True
  | s :: D => Broken c ε κ P D ∧ P s ∧ ∃ i, Fits ρ q c ε i D ∧ κ * tol c ε s < total ρ q i s

def BreakDim (c ε κ : ℝ) (P : List (Exp H A) → Prop) (d : ℕ) : Prop := ∀ D, Broken ρ q c ε κ P D → D.length ≤ d

variable {ρ q rew nxt} {c ε κ S M : ℝ} {w : W} {i₀ : ι} {d : ℕ} {P : List (Exp H A) → Prop}

theorem pick_spec [Fintype ι] [Nonempty ι] {D : List (List (Exp H A))} (h0 : Fits ρ q c ε i₀ D) :
    Fits ρ q c ε (pick ρ q c ε D) D ∧ ρ i₀ ≤ ρ (pick ρ q c ε D) := by
  classical
  have hne : (univ.filter fun i => Fits ρ q c ε i D).Nonempty := ⟨i₀, by simpa using h0⟩
  have hs := Classical.choose_spec (exists_max_image _ ρ hne)
  rw [pick, dite_eq_left hne]
  exact ⟨by simpa using hs.1, hs.2 i₀ (by simpa using h0)⟩

/-- The agent's income, whatever the world does, as long as the right hypothesis explains the agent's OWN closed stretches. -/
theorem agent_ge [Fintype ι] [Nonempty ι] (hP : ∀ s, P s → |total ρ q i₀ s| ≤ tol c ε s)
    (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S) (hM : ∀ l h a, ρ i₀ - rew w l h a ≤ M) (hc : 0 ≤ κ * c) (hε : 0 ≤ κ * ε)
    (hC : 0 ≤ S + M) (hd : BreakDim ρ q c ε κ P d) :
    ∀ n l h, Along ρ q rew nxt c ε κ P w n l h → Broken ρ q c ε κ P (mem ρ q c ε κ l).1 →
      total ρ q (pick ρ q c ε (mem ρ q c ε κ l).1) (mem ρ q c ε κ l).2 ≤ κ * tol c ε (mem ρ q c ε κ l).2 →
      n * (ρ i₀ - κ * ε) + top (q (pick ρ q c ε (mem ρ q c ε κ l).1)) h
        - (d - (mem ρ q c ε κ l).1.length) * (S + M + κ * c) - S - κ * c
        + (total ρ q (pick ρ q c ε (mem ρ q c ε κ l).1) (mem ρ q c ε κ l).2 - κ * ε * (mem ρ q c ε κ l).2.length) ≤
        life rew nxt w (agent ρ q c ε κ) n l h := by
  classical
  intro n
  induction n with
  | zero =>
    intro l h _ hB ht
    have h1 := (top_mem (hS (pick ρ q c ε (mem ρ q c ε κ l).1)) h).2
    have h2 : (((mem ρ q c ε κ l).1.length : ℕ) : ℝ) ≤ d := by exact_mod_cast hd _ hB
    have h3 := mul_nonneg (sub_nonneg.mpr h2) (add_nonneg hC hc)
    simp only [life, tol] at ht ⊢; push_cast; linarith
  | succ n ih =>
    intro l h hA hB ht
    obtain ⟨hA0, hA1⟩ := hA
    set D := (mem ρ q c ε κ l).1 with hD
    set cur := (mem ρ q c ε κ l).2 with hcur
    set i := pick ρ q c ε D with hi
    set a := greedy (q i) h with ha
    set x := exper rew nxt w l h a with hx
    have hact : agent ρ q c ε κ l h = a := rfl
    have hp := pick_spec (i₀ := i₀) (D := D) (c := c) (ε := ε) (ρ := ρ) (q := q) fun s hs => hP s (hA0 s hs)
    have he : err ρ q i x = top (q i) h + ρ i - rew w l h a - top (q i) (nxt w l h a) := by
      rw [← q_greedy (q i) h]; rfl
    have htot : total ρ q i (x :: cur) = err ρ q i x + total ρ q i cur := by simp [total]
    rw [hact, ← hx] at hA1
    have h1 := (top_mem (hS i) h).2
    by_cases hv : κ * tol c ε (x :: cur) < total ρ q i (x :: cur)
    · have hm : mem ρ q c ε κ (x :: l) = ((x :: cur) :: D, []) := by simp only [mem, ← hD, ← hcur, ← hi, hv, ite_true]
      have hPx : P (x :: cur) := by
        have : ∀ s ∈ (mem ρ q c ε κ (x :: l)).1, P s := by cases n <;> [exact hA1; exact hA1.1]
        exact this _ (by rw [hm]; exact List.mem_cons_self)
      have := ih (x :: l) (nxt w l h a) hA1 (by rw [hm]; exact ⟨hB, hPx, i, hp.1, hv⟩)
        (by rw [hm]; simpa [total, tol] using hc)
      rw [hm] at this
      have h2 := (top_mem (hS (pick ρ q c ε ((x :: cur) :: D))) (nxt w l h a)).1
      have h3 := hM l h a
      simp only [life, hact, ← hx]
      simp only [total, tol, List.length_cons, List.length_nil, List.map_nil, List.sum_nil] at this ht ⊢
      push_cast at this ⊢
      linarith
    · have hm : mem ρ q c ε κ (x :: l) = (D, x :: cur) := by simp only [mem, ← hD, ← hcur, ← hi, hv, ite_false]
      have := ih (x :: l) (nxt w l h a) hA1 (by rw [hm]; exact hB) (by rw [hm]; exact not_lt.mp hv)
      rw [hm] at this
      simp only [← hi, htot, List.length_cons] at this
      have h2 := hp.2
      simp only [life, hact, ← hx]
      push_cast at this ⊢
      rw [he] at this
      linarith

/-- MAIN. One life, no resets, any world, noise included. `p` is the joint prior over worlds and luck. If
* no policy beats the promised rates by more than `B` on average (`hU`),
* outside an unlucky set of probability `δ`, the right hypothesis explains the stretches the agent itself lives (`hA`),
then the agent's expected loss against every history-dependent policy, hence against the Bayes-adaptive optimum, is at most
`n κ ε + d (S + M + κ c) + S + κ c + B + n M δ`. The error that matters is `ε`, the AVERAGE over a stretch. -/
theorem near_bayes_optimal [Fintype W] [Fintype ι] [Nonempty ι] [DecidableEq W] (t : W → ι) (bad : Finset W)
    (P : W → List (Exp H A) → Prop) (hP : ∀ w s, P w s → |total ρ q (t w) s| ≤ tol c ε s)
    (hS : ∀ i h a, 0 ≤ q i h a ∧ q i h a ≤ S) (hM : ∀ w l h a, ρ (t w) - rew w l h a ≤ M)
    (hc : 0 ≤ κ * c) (hε : 0 ≤ κ * ε) (hS0 : 0 ≤ S) (hM0 : 0 ≤ M) (hd : ∀ w, BreakDim ρ q c ε κ (P w) d)
    (p : W → ℝ) (hp : ∀ w, 0 ≤ p w) (h1 : ∑ w, p w = 1) {δ B : ℝ} (hδ : ∑ w ∈ bad, p w ≤ δ) (n : ℕ) (h : H)
    (hA : ∀ w ∉ bad, Along ρ q rew nxt c ε κ (P w) w n [] h) (π : List (Exp H A) → H → A)
    (hU : ∑ w, p w * life rew nxt w π n [] h ≤ ∑ w, p w * (n * ρ (t w)) + B) :
    ∑ w, p w * life rew nxt w π n [] h - ∑ w, p w * life rew nxt w (agent ρ q c ε κ) n [] h ≤
      n * (κ * ε) + d * (S + M + κ * c) + S + κ * c + B + n * M * δ := by
  have low : ∀ (w : W) (π : List (Exp H A) → H → A) n l h, n * (ρ (t w) - M) ≤ life rew nxt w π n l h := by
    intro w π n
    induction n with
    | zero => intro l h; simp [life]
    | succ n ih => intro l h; have := ih (exper rew nxt w l h (π l h) :: l) (nxt w l h (π l h)); have := hM w l h (π l h)
                   simp only [life]; push_cast; linarith
  set C := n * (κ * ε) + d * (S + M + κ * c) + S + κ * c with hCdef
  have hC0 : 0 ≤ C := by positivity
  have key : ∀ w, p w * (n * ρ (t w)) - p w * life rew nxt w (agent ρ q c ε κ) n [] h ≤
      p w * C + if w ∈ bad then p w * (n * M) else 0 := by
    intro w
    rw [← mul_sub]
    split_ifs with hb
    · rw [← mul_add]
      exact mul_le_mul_of_nonneg_left (by linarith [low w (agent ρ q c ε κ) n [] h]) (hp w)
    · rw [add_zero]
      refine mul_le_mul_of_nonneg_left ?_ (hp w)
      have := agent_ge (hP w) hS (hM w) hc hε (add_nonneg hS0 hM0) (hd w) n [] h (hA w hb) (by simp [mem, Broken])
        (by simpa [mem, total, tol] using hc)
      have h2 := (top_mem (hS (pick ρ q c ε (mem ρ q c ε κ ([] : List (Exp H A))).1)) h).1
      simp only [mem, total, List.length_nil, List.map_nil, List.sum_nil] at this h2
      push_cast at this
      linarith
  have hsum := sum_le_sum fun w (_ : w ∈ univ) => key w
  rw [sum_sub_distrib, sum_add_distrib, ← sum_mul, h1, one_mul, sum_ite_mem, univ_inter, ← sum_mul] at hsum
  have : (∑ w ∈ bad, p w) * (n * M) ≤ δ * (n * M) := mul_le_mul_of_nonneg_right hδ (by positivity)
  linarith

/-- How many promises can break. Suppose a stretch's total error is linear in `k` numbers `Ψ s` that summarise the stretch, up to the
tolerance (`hlin`: noise and misfit go here). Then fewer than `K` can break, once `K` satisfies the inequality `hK`. -/
theorem breakDim_linear {k : ℕ} (hk : 0 < k) (Ψ : List (Exp H A) → Fin k → ℝ) (θ : ι → Fin k → ℝ) {b G : ℝ} (hb : 0 < b)
    (hG : 0 ≤ G) (hc : 0 < c) (hε : 0 ≤ ε) (hκ : 1 < κ) (hlin : ∀ s, P s → ∀ i, |total ρ q i s - θ i ⬝ᵥ Ψ s| ≤ tol c ε s)
    (hΨ : ∀ s, P s → Ψ s ⬝ᵥ Ψ s ≤ (G * tol c ε s) ^ 2) (hθ : ∀ i, θ i ⬝ᵥ θ i ≤ b ^ 2) (K : ℕ)
    (hK : (k : ℝ) * Real.log (1 + K * (b / 2) ^ 2 * G ^ 2 / (k * 1 ^ 2)) <
      (κ - 1) ^ 2 / (4 * 1 ^ 2) * Real.log (1 + K / ((κ - 1) ^ 2 / (4 * 1 ^ 2) + 1))) : BreakDim ρ q c ε κ P K := by
  have hpos : ∀ s : List (Exp H A), 0 < tol c ε s := fun s => by unfold tol; positivity
  have get : ∀ D, Broken ρ q c ε κ P D → ∀ m : Fin D.length, P (D.get m) ∧
      ∃ i, κ * tol c ε (D.get m) < total ρ q i (D.get m) ∧ ∀ j : Fin D.length, m < j → |total ρ q i (D.get j)| ≤ tol c ε (D.get j) := by
    intro D
    induction D with
    | nil => intro _ m; exact m.elim0
    | cons s D ih =>
      rintro ⟨hD, hs, i, hf, hv⟩ m
      refine Fin.cases ⟨hs, i, hv, fun j => ?_⟩ (fun m => ?_) m
      · exact Fin.cases (fun h => absurd h (lt_irrefl _)) (fun j _ => hf _ (List.get_mem D j)) j
      · obtain ⟨h1, i, h2, h3⟩ := ih hD m
        exact ⟨h1, i, h2, fun j => Fin.cases (fun h => absurd h (Fin.not_lt_zero _)) (fun j h => h3 j (Fin.succ_lt_succ_iff.mp h)) j⟩
  have drop : ∀ (D : List (List (Exp H A))) (m : ℕ), Broken ρ q c ε κ P D → Broken ρ q c ε κ P (D.drop m) := by
    intro D
    induction D with
    | nil => intro m h; simpa using h
    | cons s D ih => intro m h; cases m with
      | zero => exact h
      | succ m => exact ih m h.1
  intro D₀ hD₀
  by_contra hlt
  push Not at hlt
  set D := D₀.drop (D₀.length - K) with hDdef
  have hlen : D.length = K := by rw [hDdef, List.length_drop]; omega
  choose h1 i h2 h3 using get D (drop _ _ hD₀)
  let u : Fin D.length → Fin k → ℝ := fun m => (tol c ε (D.get m.rev))⁻¹ • Ψ (D.get m.rev)
  have hu : ∀ (j : ι) m, θ j ⬝ᵥ u m = θ j ⬝ᵥ Ψ (D.get m.rev) / tol c ε (D.get m.rev) := fun j m => by
    simp only [u, dotProduct_smul, smul_eq_mul]; rw [inv_mul_eq_div]
  have := RobustBandit.subsequence_telescoping_bound hk u (fun m => θ (i m.rev)) (b / 2) G 1 (κ - 1)
    (by positivity) hG one_pos (by linarith)
    (fun m => by
      have h := hΨ _ (h1 m.rev)
      simp only [u, dotProduct_smul, smul_dotProduct, smul_eq_mul]
      rw [← mul_assoc, ← mul_inv, inv_mul_le_iff₀ (mul_pos (hpos _) (hpos _))]
      calc _ ≤ _ := h
        _ = _ := by ring)
    (fun m => by have := hθ (i m.rev); linarith)
    (fun j m hjm => by
      have a := h3 m.rev j.rev (Fin.rev_lt_rev.mpr hjm)
      have b := hlin _ (h1 j.rev) (i m.rev)
      rw [hu, abs_div, abs_of_pos (hpos _), div_le_iff₀ (hpos _)]
      rw [abs_le] at a b ⊢; constructor <;> linarith [a.1, a.2, b.1, b.2])
    (fun m => by
      have a := h2 m.rev
      have b := (abs_le.mp (hlin _ (h1 m.rev) (i m.rev))).2
      rw [hu, le_div_iff₀ (hpos _)]; linarith)
  simp only [hlen] at this
  linarith

/-- When the agent follows hypothesis `i`, its total error over the stretch is promise minus pay, up to the end values. No step of
the world is predicted, only the income. -/
theorem total_own (i : ι) :
    ∀ (s : List (Exp H A)) (h h' : H), (∀ x ∈ s, q i x.1.1 x.1.2 = top (q i) x.1.1) →
      List.IsChain (fun x y => x.1.1 = y.2.2) s → (∀ x ∈ s.head?, x.2.2 = h') → (∀ x ∈ s.getLast?, x.1.1 = h) → s ≠ [] →
      total ρ q i s = s.length * ρ i - (s.map fun x => x.2.1).sum + top (q i) h - top (q i) h' := by
  intro s
  induction s with
  | nil => intro _ _ _ _ _ _ h; exact absurd rfl h
  | cons x s ih =>
    intro h h' hg hch hh hl _
    have hx : x.2.2 = h' := hh x (by simp)
    have hgx := hg x List.mem_cons_self
    cases s with
    | nil =>
      have : x.1.1 = h := hl x (by simp)
      rw [this] at hgx
      simp only [total, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, List.length_cons, List.length_nil, err, hgx, hx, this]
      push_cast; ring
    | cons y s =>
      have hxy : x.1.1 = y.2.2 := by simpa using (List.isChain_cons_cons.mp hch).1
      have := ih h x.1.1 (fun z hz => hg z (List.mem_cons_of_mem _ hz)) (List.isChain_cons_cons.mp hch).2
        (fun z hz => by simp at hz; rw [← hz, hxy]) (fun z hz => hl z (by simpa using hz)) (by simp)
      simp only [total, List.map_cons, List.sum_cons, List.length_cons] at this ⊢
      rw [this, err, hgx, hx]; push_cast; ring

end Promise
#print axioms Promise.agent_ge
#print axioms Promise.near_bayes_optimal
#print axioms Promise.breakDim_linear
#print axioms Promise.total_own
