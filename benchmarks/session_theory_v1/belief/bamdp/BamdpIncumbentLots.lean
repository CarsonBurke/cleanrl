import BamdpIncumbent

/-!
# `BamdpIncumbent` with lots, and with skills that get lost again

By the reviewer of `BamdpIncumbent`. `price_with_lots`: an agent that may draw lots, safe on average where nothing pays. For some skill, the chance that its life ever differs from the life without that skill is at most the allowance over the practices of a full search. Practices may show anything that is the
same in all these worlds, how far each skill has come included (`shown_kind`). `Kept`: each use of a skill is charged like a practice, with what it pays now, so that a skill may be lost again; pay already made counts towards the allowance.
-/

open Finset
open scoped ENNReal
attribute [local instance 10] Classical.propDecidable
set_option linter.unusedSectionVars false
namespace Bamdp
namespace Practice
namespace Incumbent
variable {I O : Type*} {E : Earner} {val : O → ℝ} {N : ℕ} {α C : ℝ}

/-! ### Agents with lots, agents that see movement -/

section Lots
variable [Fintype I] {c₁ c₂ c₀ Z a G : ℝ}

/-- How far skill `g` has come (`moved`, for practices that may show anything). -/
noncomputable def way (c₁ c₂ c₀ : ℝ) (g : I) (t : ℕ) (H : List (I × O)) : ℝ := c₁ * tries g H + c₂ * (H.length - tries g H : ℕ) + c₀ * (t - H.length : ℕ)

/-- The life in a world that differs from `w0` only where skill `g` has gone the way `Z`, if in `w0` it never does. -/
lemma life_same {w0 w : ℕ → List (I × O) → I → O} {g : I} (hw : ∀ t H i, w t H i ≠ w0 t H i → i = g ∧ Z ≤ way c₁ c₂ c₀ g t H) (act : ℕ → State I O → Option I)
    (h : ∀ t < N, way c₁ c₂ c₀ g t (life E val w0 act t).seen < Z) : ∀ t ≤ N, life E val w act t = life E val w0 act t := by
  intro t
  induction t with
  | zero => intro _; rfl
  | succ t ih =>
    intro ht
    rw [life, life, ih (by omega)]
    cases act t (life E val w0 act t) with
    | none => rfl
    | some i =>
      have h5 : w t (life E val w0 act t).seen i = w0 t (life E val w0 act t).seen i := by
        by_contra hne; exact absurd (hw _ _ _ hne).2 (not_le.2 (h t (by omega)))
      simp only [step, h5]

/-- **How many skills one life can reach.** One agent without lots, any world `w0` (it may show how far each skill has come, or anything else), and worlds `w g` that differ from `w0` only where `g` has gone the way `Z`. With `n` practices in `w0`, the number of skills `g` whose
world the agent can tell from `w0` is at most `n (c₁ + (K - 1) c₂) / (Z - c₀ N)`. -/
theorem reached (h2 : 0 ≤ c₂) (h12 : c₂ ≤ c₁) (h0 : 0 ≤ c₀) {w0 : ℕ → List (I × O) → I → O} {w : I → ℕ → List (I × O) → I → O} (hw : ∀ g t H i, w g t H i ≠ w0 t H i → i = g ∧ Z ≤ way c₁ c₂ c₀ g t H) (act : ℕ → State I O → Option I) :
    ((univ.filter fun g => life E val (w g) act N ≠ life E val w0 act N).card : ℝ) * (Z - c₀ * N) ≤ (life E val w0 act N).seen.length * (c₁ + (Fintype.card I - 1) * c₂) := by
  set L := life E val w0 act with hL
  set A := univ.filter fun g => life E val (w g) act N ≠ L N
  have hmono : ∀ g t, tries g (L t).seen ≤ tries g (L (t + 1)).seen ∧ (L t).seen.length ≤ (L (t + 1)).seen.length := by
    intro g t; rw [hL, life]; cases act t (life E val w0 act t) with
    | none => rw [step]; split_ifs <;> exact ⟨le_rfl, le_rfl⟩
    | some i => simp [step, tries]
  have m1 : ∀ g, Monotone fun t => tries g (L t).seen := fun g => monotone_nat_of_le_succ fun t => (hmono g t).1
  have hgo : ∀ g ∈ A, Z - c₀ * N ≤ (c₁ - c₂) * tries g (L N).seen + c₂ * (L N).seen.length := by
    intro g hg
    by_contra hno
    refine (mem_filter.1 hg).2 (life_same (hw g) act (fun t ht => ?_) N le_rfl)
    have m2 : Monotone fun t => (L t).seen.length := monotone_nat_of_le_succ fun t => (hmono g t).2
    have hcnt : tries g (L t).seen ≤ (L t).seen.length := by rw [← sum_tries]; exact single_le_sum (f := fun i => tries i (L t).seen) (fun _ _ => Nat.zero_le _) (mem_univ g)
    rw [way, Nat.cast_sub hcnt]
    have e1 : (tries g (L t).seen : ℝ) ≤ tries g (L N).seen := by exact_mod_cast m1 g ht.le
    have e2 : ((L t).seen.length : ℝ) ≤ (L N).seen.length := by exact_mod_cast m2 ht.le
    have e3 : ((t - (L t).seen.length : ℕ) : ℝ) ≤ N := by exact_mod_cast (by omega : t - (L t).seen.length ≤ N)
    have f1 := mul_le_mul_of_nonneg_left e1 (sub_nonneg.2 h12)
    have f2 := mul_le_mul_of_nonneg_left e2 h2
    have f3 := mul_le_mul_of_nonneg_left e3 h0
    linarith [not_le.1 hno]
  have h3 := sum_le_sum hgo
  rw [sum_const, nsmul_eq_mul, sum_add_distrib, sum_const, nsmul_eq_mul, ← mul_sum] at h3
  have h4 : ∑ g ∈ A, (tries g (L N).seen : ℝ) ≤ (L N).seen.length := by
    have : ∑ g ∈ A, tries g (L N).seen ≤ (L N).seen.length := by rw [← sum_tries]; exact sum_le_sum_of_subset (subset_univ _)
    exact_mod_cast this
  have h5 : (A.card : ℝ) ≤ Fintype.card I := by exact_mod_cast card_le_univ A
  have hn : (0 : ℝ) ≤ (L N).seen.length := Nat.cast_nonneg _
  have h6 := mul_le_mul_of_nonneg_left h4 (sub_nonneg.2 h12)
  have h7 := mul_le_mul_of_nonneg_right h5 (mul_nonneg h2 hn)
  linarith

lemma got_le (hE : ∀ k, E.u k ≤ G) (hG : 0 ≤ G) (hval : ∀ o, val o ≤ G) {w : ℕ → List (I × O) → I → O} {act : ℕ → State I O → Option I} (t : ℕ) : best val (life E val w act t).seen ≤ G ∧ (life E val w act t).got ≤ G * t := by
  induction t with
  | zero => simp [life, best, hG]
  | succ t ih =>
    rw [life]; push_cast
    cases act t (life E val w act t) with
    | none =>
      rw [step]; split_ifs
      · exact ⟨ih.1, by simp only; linarith [ih.1, ih.2]⟩
      · exact ⟨ih.1, by simp only; linarith [hE (life E val w act t).own, ih.2]⟩
    | some i => exact ⟨max_le ih.1 (hval _), by simp only [step]; linarith [hval (w t (life E val w act t).seen i), ih.2]⟩

/-- **The trade-off with lots.** An agent that draws lots (`p ξ`: chance that it is the agent `act ξ`), and is only *on average* never much worse than never practising, and only in the one world `w0` where nothing pays. It may see how far each skill has come, as long as that is the same in all worlds.
For some skill `g` the chance that it ever lives differently in the world where `g` pays is at most the allowance divided by the practices that a full search takes, `K (Z - c₀ N) / (c₁ + (K - 1) c₂)`; and it makes there on average at most `a N` and that chance of the rest. -/
theorem price_with_lots [Nonempty I] {Ξ : Type*} [Fintype Ξ] {p : Ξ → ℝ} (hp : ∀ ξ, 0 ≤ p ξ) (hp1 : ∑ ξ, p ξ = 1) (ha : 0 < a) (hα : 0 ≤ α) (hG : a ≤ G) (h2 : 0 ≤ c₂) (h12 : c₂ ≤ c₁) (h0 : 0 ≤ c₀) (hZ : c₀ * N < Z)
    (hval : ∀ o, val o ≤ G) {w0 : ℕ → List (I × O) → I → O} (hw0 : ∀ t H i, val (w0 t H i) = 0) {w : I → ℕ → List (I × O) → I → O} (hw : ∀ g t H i, w g t H i ≠ w0 t H i → i = g ∧ Z ≤ way c₁ c₂ c₀ g t H)
    (act : Ξ → ℕ → State I O → Option I) (hc : a * N ≤ (1 + α) * ∑ ξ, p ξ * (life (flat a) val w0 (act ξ) N).got + C) :
    ∃ g, ∃ q : ℝ, q = ∑ ξ, (if life (flat a) val (w g) (act ξ) N ≠ life (flat a) val w0 (act ξ) N then p ξ else 0) ∧
      q * (Fintype.card I * (Z - c₀ * N)) ≤ (α * a * N + C) / (a * (1 + α)) * (c₁ + (Fintype.card I - 1) * c₂) ∧ ∑ ξ, p ξ * (life (flat a) val (w g) (act ξ) N).got ≤ a * N + q * ((G - a) * N) := by
  set n : Ξ → ℝ := fun ξ => (life (flat a) val w0 (act ξ) N).seen.length with hn
  have hgot : ∀ ξ, (life (flat a) val w0 (act ξ) N).got = a * (N - n ξ) := fun ξ => (null_got ha.le N fun s _ i => Or.inl (hw0 s _ i)).2
  have hK : (1 : ℝ) ≤ Fintype.card I := by exact_mod_cast Fintype.card_pos
  have hs : 0 ≤ c₁ + (Fintype.card I - 1) * c₂ := add_nonneg (h2.trans h12) (mul_nonneg (by linarith) h2)
  have hN : ∑ ξ, p ξ * n ξ ≤ (α * a * N + C) / (a * (1 + α)) := by
    rw [le_div_iff₀ (by positivity)]
    have e : ∑ ξ, p ξ * (life (flat a) val w0 (act ξ) N).got = a * N - a * ∑ ξ, p ξ * n ξ := by
      simp only [hgot, mul_sum]
      rw [show a * (N : ℝ) = ∑ ξ, p ξ * (a * N) by rw [← sum_mul, hp1, one_mul], ← sum_sub_distrib]
      exact sum_congr rfl fun ξ _ => by ring
    rw [e] at hc; linarith
  let q : I → ℝ := fun g => ∑ ξ, (if life (flat a) val (w g) (act ξ) N ≠ life (flat a) val w0 (act ξ) N then p ξ else 0)
  have hsum : (∑ g, q g) * (Z - c₀ * N) ≤ (α * a * N + C) / (a * (1 + α)) * (c₁ + (Fintype.card I - 1) * c₂) := by
    calc (∑ g, q g) * (Z - c₀ * N) = ∑ ξ, p ξ * (((univ.filter fun g => life (flat a) val (w g) (act ξ) N ≠ life (flat a) val w0 (act ξ) N).card : ℝ) * (Z - c₀ * N)) := by
          simp only [q]; rw [sum_comm, sum_mul]
          refine sum_congr rfl fun ξ _ => ?_
          rw [← sum_filter, sum_const, nsmul_eq_mul]; ring
      _ ≤ ∑ ξ, p ξ * (n ξ * (c₁ + (Fintype.card I - 1) * c₂)) := sum_le_sum fun ξ _ => mul_le_mul_of_nonneg_left (reached h2 h12 h0 hw (act ξ)) (hp ξ)
      _ = (∑ ξ, p ξ * n ξ) * (c₁ + (Fintype.card I - 1) * c₂) := by rw [sum_mul]; exact sum_congr rfl fun ξ _ => by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right hN hs
  obtain ⟨g, hg⟩ := Finite.exists_min q
  refine ⟨g, q g, rfl, ?_, ?_⟩
  · refine le_trans ?_ hsum
    have h3 : (Fintype.card I : ℝ) * q g ≤ ∑ g, q g := by have := card_nsmul_le_sum univ q _ fun i _ => hg i; rwa [nsmul_eq_mul, card_univ] at this
    have := mul_le_mul_of_nonneg_right h3 (sub_nonneg.2 hZ.le); linarith
  · calc ∑ ξ, p ξ * (life (flat a) val (w g) (act ξ) N).got ≤ ∑ ξ, (p ξ * (a * N) + (if life (flat a) val (w g) (act ξ) N ≠ life (flat a) val w0 (act ξ) N then p ξ else 0) * ((G - a) * N)) := by
          refine sum_le_sum fun ξ _ => ?_
          split_ifs with h
          · have := (got_le (E := flat a) (w := w g) (act := act ξ) (fun _ => hG) (ha.le.trans hG) hval N).2
            have := mul_le_mul_of_nonneg_left this (hp ξ); linarith
          · rw [not_not.1 h, hgot, zero_mul, add_zero]
            refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ?_ ha.le) (hp ξ)
            have : 0 ≤ n ξ := Nat.cast_nonneg _
            linarith
      _ = a * N + q g * ((G - a) * N) := by rw [sum_add_distrib, ← sum_mul, hp1, one_mul, ← sum_mul]

/-- The worlds of `missed` and `price_of_care` are of this kind. -/
lemma shared_kind (g : I) (t : ℕ) (H : List (I × Bool)) (i : I) (h : shared c₁ c₂ c₀ Z g t H i ≠ false) : i = g ∧ Z ≤ way c₁ c₂ c₀ g t H := by
  by_contra hn; exact h (decide_eq_false hn)

/-- So are worlds in which every practice also shows how far the practised skill has come. -/
lemma shown_kind (g : I) (t : ℕ) (H : List (I × ℝ × Bool)) (i : I)
    (h : (way c₁ c₂ c₀ i t H, decide (i = g ∧ Z ≤ way c₁ c₂ c₀ g t H)) ≠ (way c₁ c₂ c₀ i t H, false)) : i = g ∧ Z ≤ way c₁ c₂ c₀ g t H := by
  simpa using h
end Lots

/-! ### Skills that may be lost again -/

namespace Kept
variable (E val) (w : ℕ → List (I × O) → I → O)

/-- One episode. `none`: earn with the earner. `some i`: practise or use skill `i`, which pays what it pays *now*. Every use is charged against the most the earner may still come to; nothing is taken as sure because it was seen once. -/
noncomputable def step (t : ℕ) (s : State I O) : Option I → State I O
  | none => ⟨s.own + 1, s.seen, s.debt, s.got + E.u s.own⟩
  | some i => ⟨s.own, (i, w t s.seen i) :: s.seen, s.debt + max 0 (E.hi s.own - val (w t s.seen i)), s.got + val (w t s.seen i)⟩

noncomputable def life (act : ℕ → State I O → Option I) : ℕ → State I O
  | 0 => ⟨0, [], 0, 0⟩
  | t + 1 => step E val w t (life act t) (act t (life act t))

/-- The test counts the pay already made, besides what the earner makes for sure in the episodes left. -/
def Test (N : ℕ) (α C : ℝ) (t : ℕ) (s : State I O) : Prop := s.debt + E.hi s.own ≤ C + α * (s.got + E.lo s.own * ((N : ℝ) - t - 1))

def Careful (N : ℕ) (α C : ℝ) (act : ℕ → State I O → Option I) : Prop := ∀ t s i, act t s = some i → Test E N α C t s

variable {E val w} {act : ℕ → State I O → Option I}

lemma own_le : ∀ t, (life E val w act t).own ≤ t
  | 0 => le_rfl
  | t + 1 => by
    have := own_le t
    rw [life]; cases act t (life E val w act t) <;> simp only [step] <;> omega

lemma covered (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : Careful E N α C act) : ∀ t ≤ N,
    (life E val w act t).debt ≤ C + α * ((life E val w act t).got + E.lo (life E val w act t).own * ((N : ℝ) - t))
  | 0, _ => by
    have h1 := hE.lo_nonneg 0
    simp only [life, Nat.cast_zero, sub_zero, zero_add]; positivity
  | t + 1, ht => by
    have ih := covered hE hv hα hC ha t (by omega)
    rw [life]
    set s := life E val w act t
    have hr : (0 : ℝ) ≤ (N : ℝ) - ((t + 1 : ℕ) : ℝ) := by rw [sub_nonneg]; exact_mod_cast ht
    push_cast at hr ⊢
    cases hc : act t s with
    | none =>
      refine ih.trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hα) C)
      have h1 := mul_le_mul_of_nonneg_right (hE.lo_mono s.own.le_succ) hr
      have h2 := hE.lo_le s.own
      simp only [step]; rw [Nat.succ_eq_add_one] at h1; linarith
    | some i =>
      have h1 := ha t s i hc
      rw [Test] at h1
      have h3 := hv (w t s.seen i)
      have h2 : max 0 (E.hi s.own - val (w t s.seen i)) ≤ E.hi s.own := max_le ((hE.lo_nonneg _).trans (hE.lo_hi _)) (by linarith)
      have h4 := mul_nonneg hα h3
      simp only [step]; linarith

lemma made_up (hE : E.Fair N) : ∀ t ≤ N, ∑ k ∈ range (life E val w act t).own, E.u k + ∑ j ∈ Ico (N - (t - (life E val w act t).own)) N, E.u j ≤ (life E val w act t).got + (life E val w act t).debt
  | 0, _ => by simp [life]
  | t + 1, ht => by
    have ih := made_up hE t (by omega)
    have ho := own_le (E := E) (val := val) (w := w) (act := act) t
    rw [life]
    set s := life E val w act t
    cases act t s with
    | none =>
      simp only [step]
      rw [sum_range_succ, show t + 1 - (s.own + 1) = t - s.own by omega]; linarith
    | some i =>
      simp only [step]
      have h1 : N - (t - s.own) = N - (t + 1 - s.own) + 1 := by omega
      rw [sum_eq_sum_Ico_succ_bot (by omega : N - (t + 1 - s.own) < N), ← h1]
      have h2 := hE.le_hi s.own (N - (t + 1 - s.own)) (by omega) (by omega)
      have h3 := le_max_right 0 (E.hi s.own - val (w t s.seen i))
      linarith

/-- **Never much worse, also if skills are lost again.** `w` is any world: a skill may pay today and nothing tomorrow. All pay is pay that came. -/
theorem never_much_worse (hE : E.Fair N) (hv : ∀ o, 0 ≤ val o) (hα : 0 ≤ α) (hC : 0 ≤ C) (ha : Careful E N α C act) : ∑ k ∈ range N, E.u k ≤ (1 + α) * (life E val w act N).got + C := by
  have h1 := covered (w := w) hE hv hα hC ha N le_rfl
  have h2 := made_up (val := val) (w := w) (act := act) hE N le_rfl
  have ho := own_le (E := E) (val := val) (w := w) (act := act) N
  rw [Nat.sub_sub_self ho, sum_range_add_sum_Ico _ ho] at h2
  rw [sub_self, mul_zero, add_zero] at h1
  linarith

/-- **A skill that stays is used to the end.** If the test holds at time `T` and the agent uses `g` from then on whenever it may, and `g` pays at least `G`, at least what the earner may still come to, the test goes on holding, and the agent makes `G` in every episode after `T`. -/
theorem used (hE : E.Fair N) (hα : 0 ≤ α) {g : I} {T : ℕ} (hT : T ≤ N) (hact : ∀ t s, T ≤ t → Test E N α C t s → act t s = some g) (h0 : Test E N α C T (life E val w act T)) (hG : E.hi (life E val w act T).own ≤ G) (hw : ∀ t H, T ≤ t → G ≤ val (w t H g)) :
    (life E val w act T).got + G * (N - T) ≤ (life E val w act N).got := by
  set s0 := life E val w act T with hs0
  have key : ∀ n, T + n ≤ N → (life E val w act (T + n)).own = s0.own ∧ (life E val w act (T + n)).debt = s0.debt ∧ s0.got + G * n ≤ (life E val w act (T + n)).got := by
    intro n
    induction n with
    | zero => intro _; exact ⟨rfl, rfl, by simp [hs0]⟩
    | succ n ih =>
      intro hn
      obtain ⟨h1, h2, h3⟩ := ih (by omega)
      have ht : Test E N α C (T + n) (life E val w act (T + n)) := by
        rw [Test] at h0 ⊢
        rw [h1, h2]
        refine h0.trans (add_le_add_right (mul_le_mul_of_nonneg_left ?_ hα) C)
        have h4 := mul_le_mul_of_nonneg_right ((hE.lo_hi s0.own).trans hG) (Nat.cast_nonneg n : (0 : ℝ) ≤ n)
        push_cast; linarith
      rw [← add_assoc, life, hact _ _ (by omega) ht]
      have h5 := hw (T + n) (life E val w act (T + n)).seen (by omega)
      simp only [step]
      refine ⟨h1, ?_, ?_⟩
      · rw [h1, h2, max_eq_left (by linarith), add_zero]
      · push_cast; linarith
  have h := (key (N - T) (by omega)).2.2
  rwa [Nat.add_sub_cancel' hT, Nat.cast_sub hT] at h
end Kept
end Incumbent
end Practice
end Bamdp

#print axioms Bamdp.Practice.Incumbent.reached
#print axioms Bamdp.Practice.Incumbent.price_with_lots
#print axioms Bamdp.Practice.Incumbent.Kept.never_much_worse
#print axioms Bamdp.Practice.Incumbent.Kept.used
#print axioms Bamdp.Practice.Incumbent.shown_kind
