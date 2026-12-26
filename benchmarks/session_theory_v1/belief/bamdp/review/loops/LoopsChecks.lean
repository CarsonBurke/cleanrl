import BamdpLoops

/-!
# Checks of `BamdpLoops`

* `told_bounds`: the step that `near_best` leaves to words. Whatever a learner does, gap by gap, in any order, if in every world it earns at most `n` times the best pay that is open there, it earns at most `n * told` in the mean.
* `retry`: a backup that takes the chance anew each round, where a failed round may be tried again, counts all rounds, not `Q / (1 - Q)`.
* `back_finite`: `Back` with finitely many acts leaves finitely many states. So `one_life` is about finite worlds only.
* `one_life_even`: `one_life` with the same bound, but `D H` only bounds how much more one state is worth than another. This allows infinitely many states, and `D` far below the acts of an episode. `even_of_back`: it asks for less.
* `short`: up to as many acts as there are recorded steps, `best_loop` says no more than its bound on a single step.
-/

namespace Bamdp
namespace LoopsChecks
open Loops

/-- The best pay open in the world where the loops close as `ω` says. -/
noncomputable def top : List Hope → List Bool → ℝ → ℝ
  | x :: l, b :: ω, g => top l ω (if b then max g x.G else g)
  | _, _, g => g

/-- The mean over worlds, the loops closing apart from one another, of what is earned in each. -/
def avg : List Hope → (List Bool → ℝ) → ℝ
  | [], W => W []
  | x :: l, W => x.Q * avg l (fun ω => W (true :: ω)) + (1 - x.Q) * avg l (fun ω => W (false :: ω))

theorem told_bounds {n : ℝ} : ∀ (l : List Hope), (∀ x ∈ l, 0 ≤ x.Q ∧ x.Q ≤ 1) → ∀ (g : ℝ) (W : List Bool → ℝ), (∀ ω, ω.length = l.length → W ω ≤ n * top l ω g) → avg l W ≤ n * told l g
  | [], _, g, W, hW => by simpa [avg, told, top] using hW [] rfl
  | x :: l, h, g, W, hW => by
    obtain ⟨h1, h2⟩ := h x List.mem_cons_self
    have hl := fun y (hy : y ∈ l) => h y (List.mem_cons_of_mem _ hy)
    have a1 := told_bounds l hl (max g x.G) (fun ω => W (true :: ω)) fun ω hω => by simpa [top] using hW (true :: ω) (by simp [hω])
    have a2 := told_bounds l hl g (fun ω => W (false :: ω)) fun ω hω => by simpa [top] using hW (false :: ω) (by simp [hω])
    rw [avg, told]
    have := mul_le_mul_of_nonneg_left a1 h1
    have := mul_le_mul_of_nonneg_left a2 (sub_nonneg.2 h2)
    linarith

/-- So the rule of `near_best` is that near to every such learner. -/
theorem near_every {H n g : ℝ} (l : List Hope) (h : ∀ x ∈ l, 0 ≤ x.Q ∧ x.Q ≤ 1 ∧ x.G ≤ H ∧ 0 ≤ x.C) (hg0 : 0 ≤ g) (hg : g ≤ H) (hn : 0 ≤ n) (W : List Bool → ℝ) (hW : ∀ ω, ω.length = l.length → W ω ≤ n * top l ω g) :
    avg l W - earns H l n g ≤ (l.map fun x => min (x.C * H) (n * (x.Q * (max g x.G - g)))).sum := by
  have h1 := told_bounds l (fun x hx => ⟨(h x hx).1, (h x hx).2.1⟩) g W hW
  have h2 := near_best l h n g g n hg0 le_rfl hg le_rfl hn
  linarith

/-- A round that works pays `R`; after it, and after one that fails, the next may be tried. -/
def again (Q R : ℝ) : ℕ → ℝ
  | 0 => 0
  | m + 1 => Q * (R + again Q R m) + (1 - Q) * again Q R m

theorem retry (Q R : ℝ) : ∀ m : ℕ, again Q R m = m * (Q * R)
  | 0 => by simp [again]
  | m + 1 => by rw [again, retry Q R m]; push_cast; ring

theorem back_finite {S A : Type*} [Finite A] {f : S → A → S} {D : ℕ} (h : Back f D) : Finite S := by
  rcases isEmpty_or_nonempty S with h0 | ⟨⟨s⟩⟩
  · infer_instance
  refine Finite.of_surjective (fun l : (n : Fin (D + 1)) × (Fin n → A) => (List.ofFn l.2).foldl f s) fun s' => ?_
  obtain ⟨l, h1, h2⟩ := h s s'
  exact ⟨⟨⟨l.length, by omega⟩, l.get⟩, by simpa using h2⟩

theorem short {E : Type*} [Fintype E] {r : E → ℝ} {lam M : ℝ} (hM : 0 ≤ M) (hr : ∀ e, r e - lam ≤ M) (l : List E) (hl : l.length ≤ Fintype.card E) : (l.map r).sum ≤ lam * l.length + Fintype.card E * M := by
  have h1 := List.sum_le_length_nsmul (l.map r) (lam + M) fun x hx => by
    obtain ⟨e, -, rfl⟩ := List.mem_map.1 hx; linarith [hr e]
  rw [nsmul_eq_mul, List.length_map] at h1
  have h2 : (l.length : ℝ) ≤ Fintype.card E := by exact_mod_cast hl
  nlinarith

section Even
variable {S A : Type*} [Fintype A] [Nonempty A] {f : S → A → S} {r : S → A → ℝ} {H : ℝ}

/-- `Back` gives `even` for every claim, the truth included. -/
theorem even_of_back (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℕ} (hD : Back f D) (n : ℕ) (x y : S) : hope c n x ≤ hope c n y + D * H := by
  have hH : 0 ≤ H := (h x (Classical.arbitrary A)).1.trans (h x _).2
  obtain ⟨l, h1, rfl⟩ := hD y x
  have h2 := (route c (fun s a => (h s a).1) n l y).trans (hope_moreN c hH n y l.length)
  have h3 : (l.length : ℝ) * H ≤ D * H := by gcongr
  linarith

/-- `one_try` from this alone: with the same acts left, no state is worth more than `D H` above another. -/
lemma one_try_even (c : Claim f r H) (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℝ} (even : ∀ n x y, best f r n x ≤ best f r n y + D * H) (evenc : ∀ n x y, hope c n x ≤ hope c n y + D * H) (T m : ℕ) (s s' s'' : S) :
    best f r (m + 1 + T) s - best f r m s'' ≤ hope c (m + 1 + T) s - hope c (m + 1) s' + (2 * D + 1) * H := by
  have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
  have split : ∀ (k n : ℕ) (x : S), best f r (n + k) x ≤ best f r k x + best f r n s'' + D * H := fun k n => by
    induction k with
    | zero => intro x; simpa [best] using even n x s''
    | succ k ih =>
      intro x
      refine Finset.sup'_le _ _ fun a _ => ?_
      change r x a + best f r (n + k) (f x a) ≤ _
      linarith [ih (f x a), best_act (f := f) (r := r) k x a]
  have live : ∀ (k : ℕ) (x : S), best f r k x + hope c (m + 1) s' ≤ hope c (m + 1 + k) x + D * H := fun k => by
    induction k with
    | zero => intro x; simpa [best] using evenc (m + 1) s' x
    | succ k ih =>
      intro x
      obtain ⟨a, -, ha⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := A)) fun a => r x a + best f r k (f x a)
      rw [best, ha, ← add_assoc]
      linarith [ih (f x a), act_le c (m + 1 + k) x a]
  have h1 := split (T + 1) m s
  have h2 : best f r (T + 1) s ≤ best f r T s + H := by
    rw [best_eq (fun s a => (h s a).2), best_eq (fun s a => (h s a).2)]; exact hope_more _ hH T s
  rw [show m + (T + 1) = m + 1 + T by omega] at h1
  linarith [live T s]

variable [PseudoMetricSpace (S × A)]

/-- `loss_tried` under the same. Its proof, word for word. -/
theorem loss_tried_even {ε δ : ℝ} {c : Finset (S × A) → Claim f r H} {pick : Finset (S × A) → ℕ → S → A} (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℝ} (hD : 0 ≤ D) (even : ∀ n x y, best f r n x ≤ best f r n y + D * H) (evenc : ∀ K n x y, hope (c K) n x ≤ hope (c K) n y + D * H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (hc : ∀ K n s a, Known ε K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ n : ℕ) : ∀ (K : Finset (S × A)) (s : S),
    best f r n s - got f r ε pick n K s ≤ (2 * D + 1) * H * ((tried f ε pick m₀ n K s).length + 1) + m₀ * H + n * δ := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro K s
    have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
    have hB : 0 ≤ (2 * D + 1) * H := by positivity
    have hm : 0 ≤ m₀ * H := by positivity
    rcases until_new hpick hc hδ m₀ K n s with h1 | ⟨m, T, s', rfl, -, h2, h3⟩
    · have h2 := best_le_hope (c K) n s
      have h3 : 0 ≤ (2 * D + 1) * H * (((tried f ε pick m₀ n K s).length : ℝ) + 1) := by positivity
      linarith
    · have h4 := one_try_even (c K) h even (evenc K) T m s s' (f s' (pick K m s'))
      have h5 := (h s' (pick K m s')).1
      set K' := add ε K (s', pick K m s')
      set s'' := f s' (pick K m s')
      have h8 : 0 ≤ (((tried f ε pick m₀ m K' s'').length : ℕ) : ℝ) := Nat.cast_nonneg _
      have h9 : 0 ≤ ((m + 1 + T : ℕ) : ℝ) * δ := by positivity
      push_cast at *
      by_cases hm' : m < m₀
      · have a1 : best f r m s'' ≤ m * H := by rw [best_eq fun s a => (h s a).2]; exact hope_le _ hH m s''
        have a2 : (m : ℝ) * H ≤ m₀ * H := by gcongr
        have a3 := got_nonneg (ε := ε) (pick := pick) (f := f) (fun s a => (h s a).1) m K' s''
        rw [ite_eq_left hm', List.nil_append] at h3
        rw [h3]
        have a4 : 0 ≤ ((m : ℝ) + 1) * δ := by positivity
        have a5 := mul_nonneg hB h8
        linarith
      · have a1 := ih m (by omega) K' s''
        rw [ite_eq_right hm'] at h3
        rw [h3, List.length_append, List.length_singleton]
        push_cast; linarith

/-- **`one_life` without a way back to every state.** `D` is any real number such that, with equally many acts left, no state is worth more than `D H` above another, in truth and in hope. `S` may be infinite. The proof is that of `one_life`, word for word. -/
theorem one_life_even {ε δ : ℝ} (hε : 0 ≤ ε) {c : Finset (S × A) → Claim f r H} {pick : Finset (S × A) → ℕ → S → A} (h : ∀ s a, 0 ≤ r s a ∧ r s a ≤ H) {D : ℝ} (hD : 0 ≤ D) (even : ∀ n x y, best f r n x ≤ best f r n y + D * H) (evenc : ∀ K n x y, hope (c K) n x ≤ hope (c K) n y + D * H) (hpick : ∀ K n s, hope (c K) (n + 1) s = by_ (c K) n s (pick K n s))
    (less : ∀ K K' : Finset (S × A), K ⊆ K' → ∀ s a, (c K').p s a ≤ (c K).p s a ∧ (c K').dest s a ⊆ (c K).dest s a)
    (hc : ∀ K n s a, Known ε K (s, a) → by_ (c K) n s a ≤ r s a + hope (c K) n (f s a) + δ) (hδ : 0 ≤ δ) (m₀ N M : ℕ) (K : Finset (S × A)) (s : S)
    (hM : ∀ F : Finset (S × A), ↑F ⊆ Promising (c K) m₀ N → (∀ e ∈ F, ∀ e' ∈ F, e ≠ e' → ε < dist e e') → F.card ≤ M) :
    best f r N s - got f r ε pick N K s ≤ (2 * D + 1) * H * (M + 1) + m₀ * H + N * δ := by
  classical
  have hH : 0 ≤ H := (h s (Classical.arbitrary A)).1.trans (h s _).2
  have h1 := loss_tried_even h hD even evenc hpick hc hδ m₀ N K s
  obtain ⟨h2, h3⟩ := tried_apart hε hpick m₀ N K s
  have hope_less : ∀ {K K' : Finset (S × A)}, K ⊆ K' → ∀ n s, hope (c K') n s ≤ hope (c K) n s := fun {K K'} hK n => by
    induction n with
    | zero => exact fun _ => le_rfl
    | succ n ih => exact fun s => Finset.sup'_le _ _ fun a _ => (add_le_add (less K K' hK s a).1 (Finset.sup'_le _ _ fun y hy => (ih y).trans (Finset.le_sup' (hope (c K) n) ((less K K' hK s a).2 hy)))).trans (by_le (c K) n s a)
  have h4 : (tried f ε pick m₀ N K s).Nodup := h2.imp fun {e e'} h h' => by subst h'; rw [dist_self] at h; exact absurd hε (not_le.2 h)
  have h5 : (tried f ε pick m₀ N K s).length ≤ M := by
    rw [← List.toFinset_card_of_nodup h4]
    refine hM _ (fun e he => ?_) fun e he e' he' hne => ?_
    · obtain ⟨-, K', hK, m, a1, a2, a3⟩ := h3 e (List.mem_toFinset.1 he)
      exact ⟨m, a1, a2, a3.trans (add_le_add (less K K' hK _ _).1 (Finset.sup'_le _ _ fun y hy => (hope_less hK m y).trans (Finset.le_sup' (hope (c K) m) ((less K K' hK _ _).2 hy))))⟩
    · have : Std.Symm fun e e' : S × A => ε < dist e e' := ⟨fun _ _ h => by rwa [dist_comm]⟩
      exact h2.forall (List.mem_toFinset.1 he) (List.mem_toFinset.1 he') hne
  have h6 : (2 * D + 1) * H * (((tried f ε pick m₀ N K s).length : ℝ) + 1) ≤ (2 * D + 1) * H * (M + 1) := by gcongr
  linarith

end Even

end LoopsChecks
end Bamdp

#print axioms Bamdp.LoopsChecks.told_bounds
#print axioms Bamdp.LoopsChecks.near_every
#print axioms Bamdp.LoopsChecks.retry
#print axioms Bamdp.LoopsChecks.back_finite
#print axioms Bamdp.LoopsChecks.short
#print axioms Bamdp.LoopsChecks.even_of_back
#print axioms Bamdp.LoopsChecks.one_life_even
